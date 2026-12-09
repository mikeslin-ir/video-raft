"""Join fixed retrieval ranks, saved frames and sentence/option encodings by identity."""
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import sys

import numpy as np
from attention import TokenBuilder
from corpus import CORPUS, FRAME, SPLITS, ro
from fit import cpu_only
from paths import ART, read, write
from vendor.visual import lexical, solver_indices, tokens, vector, verify_packs
from vendored_policy import Data

OPT=('gain_even6','gain_all','sentence_option','sentence_joint','lexical')
REL=('score','rank','time','even6_stem_max','even6_stem_mean','all_stem_max',
     'all_stem_mean','sentence_stem_max','caption_frame_agreement',
     'frame_gap','frame_entropy','caption_gap','caption_entropy')
BASE=len(REL[:7])


def save(name,**fields):
    path=ART/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**fields)
    tmp.replace(path)


def clips(data,manifest):
    refs=defaultdict(list)
    for i,(u,ids) in enumerate(zip(data.uids,data.ids,strict=True)):
        assert tuple(manifest['entries'][u]['top32'])==ids and len(ids)==len(set(ids))
        for j,c in enumerate(ids):
            refs[c].append((i,j))
    return refs


def images(db,paths):
    sql='select id,vec from images where id in ('+','.join('?' for _ in paths)+')'
    found=dict(db.execute(sql,paths))
    assert found.keys()==set(paths) and paths
    return np.stack([vector(found[p]) for p in paths])


def static(split):
    m=read(FRAME/'manifests'/f'{split}.json')
    data=Data(split)
    refs=clips(data,m)
    parity=verify_packs(split,m)
    n=len(data.uids)
    base=np.zeros((n,32,BASE),np.float32)
    base[:,:,:2]=data.meta[:,:,[0,3]].numpy()
    base[:,:,2]=data.meta[:,:,1:3].mean(-1).numpy()
    lex=np.zeros((n,32,8),np.float32)
    nc=np.array(list(map(len,data.ids)))
    opts=[[tokens(v) for _,v in sorted(m['entries'][u]['q']['options'].items())] for u in data.uids]
    no=np.array(list(map(len,opts)))
    ix=np.zeros((n,32),dtype=int)
    pooled=np.zeros((len(refs),1152),np.float32)
    counts=Counter()
    with closing(ro(FRAME/f'siglip/features/{split}.sqlite')) as db:
        assert dict(db.execute('select * from meta'))['complete']=='1'
        stem={u:vector(b) for u,b in db.execute('select id,vec from questions')}
        for h,(c,uses) in enumerate(refs.items()):
            row=m['clips'][c]
            fr=images(db,row['paths'])
            six=solver_indices(len(fr))
            emb=fr[six].mean(0)
            pooled[h]=emb/np.linalg.norm(emb)
            caption=tokens(row['caption'])
            ii,jj=np.array(uses).T
            cosine=fr@np.stack([stem[data.uids[i]] for i in ii]).T
            visible=cosine[six]
            base[ii,jj,3:7]=np.stack([visible.max(0),visible.mean(0),cosine.max(0),cosine.mean(0)],axis=1)
            ix[ii,jj]=h
            for i,j in uses:
                lex[i,j,:no[i]]=[lexical(caption,{0:o}) for o in opts[i]]
            counts['solver_frame_occurrences']+=len(uses)*len(six)
            counts['all_frame_occurrences']+=len(uses)*len(fr)
    gram=np.empty((n,32,32),np.float32)
    for i in range(n):
        a=pooled[ix[i]]
        gram[i]=a@a.T
    counts.update(questions=n,clips=len(refs),candidates=int(nc.sum()),pack_slots=parity,missing_frames=0)
    save('base-'+split+'.npz',uids=data.uids,nopts=no,nclips=nc,base=base,lex=lex,gram=gram)
    print('Frame/lexical join',split,counts,flush=True)
    write('base-'+split+'.json',dict(counts))


def normalized(blob,width):
    x=np.frombuffer(blob,'<f2').astype(np.float32)
    assert x.shape==(width,) and np.isfinite(x).all() and np.linalg.norm(x)>0
    return x/np.linalg.norm(x)


def separation(x):
    v=np.sort(x.astype(np.float64))
    p=np.exp(10*(v-v[-1]))
    p/=p.sum()
    return v[-1]-v[-2],-p@np.log(p)


def match(fr,six,cap,sig_query,qwen_query,x,r):
    """Populate one candidate's option rows and the symmetric scalar features."""
    n=len(x)
    sim=fr@sig_query.T
    gain=sim[:,1:]-sim[:,:1]
    sentence_sim=cap@qwen_query.T
    capsim=sentence_sim.max(0)
    x[:,0]=gain[six].max(0)
    x[:,1]=gain.max(0)
    x[:,2]=capsim[1:n+1]
    x[:,3]=capsim[n+1:]
    r[3:7]=[sim[six,0].max(),sim[six,0].mean(),sim[:,0].max(),sim[:,0].mean()]
    # Canonical order makes the floating-point agreement statistic symmetric too.
    idx=np.lexsort((x[:,3],x[:,0]))
    f=x[idx,0].astype(np.float64)
    s=x[idx,3].astype(np.float64)
    f-=f.mean()
    s-=s.mean()
    agree=(f@s)/max(1e-12,np.linalg.norm(f)*np.linalg.norm(s))
    r[7:]=[capsim[0],agree,*separation(x[:,0]),*separation(x[:,3])]
    return sim[:,1:].T, sentence_sim[:,n+1:].T


def build(split):
    m=read(FRAME/'manifests'/f'{split}.json')
    data=Data(split)
    refs=clips(data,m)
    with np.load(ART/f'base-{split}.npz') as b:
        assert b['uids'].tolist()==list(data.uids)
        no,nc,gram=b['nopts'],b['nclips'],b['gram']
        option=np.zeros((*b['lex'].shape,len(OPT)),np.float32)
        option[:,:,:,4]=b['lex']
        rel=np.zeros((*nc.shape,32,len(REL)),np.float32)
        rel[:,:,:BASE]=b['base']
    with ExitStack() as stack:
        def db(path):
            return stack.enter_context(closing(ro(path)))
        corpus=db(CORPUS)
        look=defaultdict(list)
        for kind,owner,pos,tid in corpus.execute('select kind,owner,pos,id from refs where split=? order by kind,owner,pos',(split,)):
            assert pos==len(look[kind,owner])
            look[kind,owner].append(tid)
        frames=db(FRAME/f'siglip/features/{split}.sqlite')
        queries={}
        for name,kinds,width in [('siglip',('stem','joint'),1152),('qwen',('stem','option','joint'),2560)]:
            handle=db(ART/f'{name}.sqlite')
            assert dict(handle.execute('select * from meta'))['complete']=='1'
            def fetch(ids):
                sql='select id,vec from vectors where id in ('+','.join('?' for _ in ids)+')'
                rows=dict(handle.execute(sql,ids))
                return np.stack([normalized(rows[id],width) for id in ids])
            for u in data.uids:
                queries[name,u]=fetch([id for k in kinds for id in look[k,u]])
        # fetch now refers to the Qwen store for caption sentences.
        clip_rows=np.zeros((len(data.uids),32),np.int32)
        clip_ids=list(refs)
        def bank(name, dim, lengths):
            joint=[queries[name,u][-n:] for u,n in zip(data.uids,no,strict=True)]
            return TokenBuilder(joint,len(refs),clip_rows,lengths,dim,name=='siglip')
        frame=bank('siglip',1152,[len(m['clips'][c]['paths']) for c in clip_ids])
        sentence=bank('qwen',2560,[len(look['sentence',c]) for c in clip_ids])
        for h,(c,uses) in enumerate(refs.items()):
            fr=images(frames,m['clips'][c]['paths'])
            six=solver_indices(len(fr))
            cap=fetch(look['sentence',c])
            frame.add(h,fr,m['clips'][c]['seconds'])
            sentence.add(h,cap)
            for i,j in uses:
                clip_rows[i,j]=h
                n=no[i]
                u=data.uids[i]
                f,s=match(fr,six,cap,queries['siglip',u],queries['qwen',u],option[i,j,:n],rel[i,j])
                frame.cosine[i,j,:n,:len(fr)]=f
                sentence.cosine[i,j,:n,:len(cap)]=s
    assert np.isfinite(rel).all() and np.isfinite(option).all()
    save('attention-'+split+'.npz',uids=data.uids,clip_rows=clip_rows,
         **frame.fields('frame'),**sentence.fields('sentence'))
    save('evidence-'+split+'.npz',uids=data.uids,nopts=no,nclips=nc,clip_rows=clip_rows,clip_ids=clip_ids,gram=gram,option=option,rel=rel)
    print(split,'complete clip-option rows',int(nc@no),flush=True)


if __name__=='__main__':
    cpu_only()
    for split in SPLITS:
        if sys.argv[1]=='static':
            static(split)
        elif sys.argv[1]=='encoded':
            cached=ART/f'evidence-{split}.npz'
            if cached.is_file() and (ART/f'attention-{split}.npz').is_file():
                with np.load(cached) as f:
                    if 'clip_rows' in f:
                        print(split,'reusing joined evidence',flush=True)
                        continue
            build(split)
        else:
            raise ValueError(sys.argv[1])
