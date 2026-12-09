"""Exact question/clip/text joins, plus immutable CPU S1 scores for one fit."""
import json
import re
from functools import lru_cache
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from common_v4 import *
import fit_clue
from train_b import Bank
from features_u import ro, parsed
from access_b import keyed_text_connection

class Engineered:
    def __init__(self, split):
        require(split in ('train','open'),'Only train/open features')
        self.rows=read(B/(split+'.json'))
        if split=='train':
            bank=torch.load(TRAIN, map_location='cpu', weights_only=True, mmap=True)
            uids=bank['uids']
            self.x,self.gold,self.valid=fit_clue.train_features(self.rows)
            for i,u in enumerate(uids):
                require(bank['ids'][i]==self.rows[u]['ids'] and
                        np.flatnonzero(self.gold[i]).tolist()==self.rows[u]['gold'],'Train UID/rank mismatch')
        else:
            require(sha(S1/'open-features.npz')==old.OPEN_FEATURES_SHA,'Open-only features changed')
            with np.load(S1/'open-features.npz') as bank:
                uids=bank['uids'].tolist()
                self.x,self.valid=bank['rel'].astype(float),bank['valid']
                require(all([c for c in ids if c]==self.rows[u]['ids']
                            for u,ids in zip(uids,bank['ids'].tolist(),strict=True)),'Open candidate order')
            self.gold=None
        self.index={u:i for i,u in enumerate(uids)}
        require(self.index.keys()==self.rows.keys(),'Feature/question census')
        self.centered=fit_clue.center(self.x,self.valid)[0]

    def apply(self, model):
        self.standard=self.centered/model['sd']
        self.scores=model['slope']*self.standard[:,:,0]+self.standard[:,:,1:]@model['weights']
        self.a=model['a']

    def inputs(self,u,rank,device):
        i=self.index[u]
        positions=rank.cpu().numpy()
        return dict(standard=torch.tensor(self.standard[i,positions],dtype=torch.float,device=device),
                    prior=torch.tensor(self.a*self.scores[i,positions],device=device))

    def fit(self,uids):
        selected=set(uids)
        ix=[i for u,i in self.index.items() if u in selected]
        require(len(ix)==len(uids),'Invalid fit UIDs')
        pos=[i for i in ix if self.gold[i].any()]
        model=fit_clue.fit(self.x[pos],self.gold[pos],self.valid[pos])
        self.apply(dict(model,a=1.))
        model['a']=calibrate(self.scores[pos],self.gold[pos],self.valid[pos])
        self.apply(model)
        return model

def calibration_loss(scale, scores, gold, valid):
    # P(hit) = P(first positive) + sum over negative first draws of
    # P(first i) * P(positive) / (1-P(first i)).
    z=np.where(valid,scale*scores,-np.inf)
    z=z-z.max(1,keepdims=True)
    mass=np.exp(z)
    total=mass.sum(1,keepdims=True)
    p=mass/total
    g=(p*gold).sum(1)
    # Compute exclusion sums directly for dominant clips to avoid cancellation.
    denom=total-mass
    i,j=np.where((denom < total*1e-8)&valid)
    if len(i):
        other=mass[i].copy()
        other[np.arange(len(i)),j]=0.
        denom[i,j]=other.sum(1)
    hit=g*(1+(np.where(valid&~gold,mass,0.)/denom).sum(1))
    logp=z-np.log(total)
    return np.mean(-np.log(hit)-.25*np.where(gold,logp,0.).sum(1)/gold.sum(1))

def calibrate(scores,gold,valid):
    lo,hi=.01,35.
    for _ in range(32):
        x,y=(2*lo+hi)/3,(lo+2*hi)/3
        if calibration_loss(x,scores,gold,valid)<=calibration_loss(y,scores,gold,valid):
            hi=y
        else:
            lo=x
    return (lo+hi)/2

class TextBank:
    """Snapshot only the exact text rows referenced by the registered candidate lists."""
    def __init__(self,split,rows,catalog):
        self.split='val' if split=='open' else 'train'
        if split=='train':
            with (SPLIT/'inputs/train-top8.jsonl').open() as stream:
                self.words={r['uid']:parsed(r) for r in map(json.loads,stream)}
        else:
            self.words={u:parsed(q['row']) for u,q in old.archived_input('manifest.json')['questions'].items()}
        def connect(name):
            path=EVIDENCE/(name+'.sqlite')
            with keyed_text_connection(path):
                return ro(path)
        self.refs=connect('texts')
        self.query_ids={}
        self.sentence_ids={}
        sig_ids=set()
        qwen_ids=set()
        for u in sorted(rows):
            parts=self.words[u]
            n=rows[u]['n'] if split=='train' else len(parts)//2
            stem=self.text_ids(u,'stem',parts[:1])
            bare=self.text_ids(u,'option',parts[1:1+n])
            joint=self.text_ids(u,'joint',parts[1+n:])
            self.query_ids[u]=(stem,bare,joint)
            sig_ids.update(stem+bare+joint)
            qwen_ids.update(stem+bare+joint)
        for cid in sorted({cid for row in rows.values() for cid in row['ids']}):
            parts=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',catalog[cid]['caption'].strip())]
            ids=self.text_ids(cid,'sentence',parts)
            self.sentence_ids[cid]=ids
            qwen_ids.update(ids)
        self.refs.close()
        self.sig,sig_hash=fetch_vectors(connect('siglip'),sig_ids,1152)
        self.qwen,qwen_hash=fetch_vectors(connect('qwen'),qwen_ids,2560)
        self.pin=dict(bindings=object_hash([self.query_ids,self.sentence_ids]),siglip=sig_hash,qwen=qwen_hash)

    def text_ids(self,owner,kind,expected):
        refs=self.refs.execute('select pos,id,text from refs join texts using(id) '
                               'where split=? and kind=? and owner=? order by pos',(self.split,kind,owner)).fetchall()
        require([(p,t) for p,_,t in refs]==list(enumerate(expected)),'Text identity mismatch '+owner+'/'+kind)
        return [i for _,i,_ in refs]

def fetch_vectors(db,ids,width):
    rows={}
    digest=hashlib.sha256()
    ordered=sorted(ids)
    try:
        for start in range(0,len(ordered),256):
            batch=ordered[start:start+256]
            result=db.execute(f"SELECT id,vec FROM vectors WHERE id IN ({','.join(['?']*len(batch))}) ORDER BY id",batch)
            for expected,(idx,blob) in zip(batch,result,strict=True):
                require(idx==expected and len(blob)==width*2,'Embedding row identity or size changed')
                digest.update(idx.to_bytes(8,'big'))
                digest.update(blob)
                rows[idx]=blob
    finally:
        db.close()
    return rows,digest.hexdigest()

def normalized(rows,ids):
    x=torch.from_numpy(np.stack([np.frombuffer(rows[i],dtype='<f2') for i in ids])).float()
    require(torch.isfinite(x).all() and (x.norm(dim=-1)>0).all(),'Invalid embedding')
    return torch.nn.functional.normalize(x)

class FullBank(Bank):
    def __init__(self,split):
        super().__init__(split)
        self.embeddings=TextBank(split,self.rows,self.catalog)
        pin=load_commit(ROOT/'amendments/0002.json')['embeddings'][split]
        require(self.embeddings.pin==pin,'Frozen embedding bytes or bindings changed: '+split)
        self.words=self.embeddings.words

    @lru_cache(128)
    def question(self,u):
        bank=self.embeddings
        stem,bare,joint=bank.query_ids[u]
        original=self.queries[self.text[u]]
        checked=torch.cat([normalized(db,stem+bare) for db in (bank.sig,bank.qwen)],1)
        require(torch.allclose(original,checked,atol=1e-7,rtol=1e-6),'B query text ID mismatch '+u)
        return normalized(bank.sig,stem+joint),normalized(bank.qwen,joint)

    @lru_cache(512)
    def sentences(self,cid):
        bank=self.embeddings
        return normalized(bank.qwen,bank.sentence_ids[cid])

    def full(self,u,tag,device,eng):
        f=self.features(u,tag,device)
        ranks=f['rank']
        sig,qwen=self.question(u)
        sentences=[self.sentences(self.rows[u]['ids'][j]) for j in ranks.tolist()]
        lengths=torch.tensor([len(s) for s in sentences])
        f.update(eng.inputs(u,ranks,device),joint_sig=sig.to(device),joint_qwen=qwen.to(device),
                 stem_qwen=f['queries'][0,1152:],
                 sentences=pad_sequence(sentences,batch_first=True).to(device),
                 sentence_valid=(torch.arange(max(lengths))[None,:]<lengths[:,None]).to(device))
        return f
