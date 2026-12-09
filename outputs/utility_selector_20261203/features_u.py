"""Read-only feature joins. Model tensors have an explicit allowlist."""
import json
import mmap
import re
import sqlite3
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from study import HERE, require, E1, RULES, sha, feature_paths
from stage0_vendor.utils.data import question_options

FIELDS = {'frames','valid','frame_time','clip_time','caption','sig','qwen','keep','rank_score'}

def ro(path):
    return sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)

def vectors(db,table,ids,width):
    sql = f"SELECT id,vec FROM {table} WHERE id IN ({','.join('?' for _ in ids)})"
    rows = dict(db.execute(sql,ids))
    require(rows.keys()==set(ids),'Missing frozen embedding')
    array = np.stack([np.frombuffer(rows[k],dtype='<f2') for k in ids])
    require(array.shape==(len(ids),width),'Invalid vector shape')
    vec = torch.from_numpy(array).float()
    require(torch.isfinite(vec).all() and (vec.norm(dim=-1)>0).all(),'Invalid embedding')
    return normalize(vec)

def parsed(row):
    opts, embedded = question_options(row)
    stem = row['question'].strip()
    if embedded:
        stem = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*',stem,maxsplit=1)[0].strip()
    bare = [opts[k].strip() for k in sorted(opts)]
    return [stem,*bare,*[stem+' '+o for o in bare]]

class Bank:
    def __init__(self,split):
        self.split = split
        paths = feature_paths(split)
        with paths['manifest'].open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            end = data.find(b', "entries":')
            require(end>0,'Unknown frame manifest')
            self.catalog = json.loads(data[:end]+b'}')['clips']
        self.images = ro(paths['images'])
        self.refs = ro(paths['refs'])
        self.encoders = [ro(paths[k]) for k in ('siglip','qwen')]
        data = torch.load(paths['pool'],weights_only=True,mmap=True,map_location='cpu')
        self.index = {u:i for i,u in enumerate(data['uids'])}
        self.data = {k:data[k] for k in ('ids','q','clips','meta','valid')}

    def text(self,u,row=None):
        refs = self.refs.execute("""select kind,pos,id,text from refs join texts using(id)
            where split=? and owner=? and kind in ('stem','option','joint')
            order by case kind when 'stem' then 0 when 'option' then 1 else 2 end,pos""",(self.split,u)).fetchall()
        if row is not None:
            require([r[3] for r in refs]==parsed(row),'Text/parser cache drift')
        ids = [r[2] for r in refs]
        return [vectors(db,'vectors',ids,w) for db,w in zip(self.encoders,(1152,2560))]

    def get(self,u,row=None):
        i = self.index[u]
        ids = self.data['ids'][i]
        n = len(ids)
        require(len(set(ids))==n and 2<=n<=32,'Invalid candidate pool')
        sig,qwen = self.text(u,row)
        require(len(sig)==len(qwen) and len(sig)>=5 and len(sig)%2==1,'Option alignment')
        frame_rows, times = [],[]
        for cid in ids:
            c = self.catalog[cid]
            frame_rows.append(vectors(self.images,'images',c['paths'],1152))
            sec = torch.tensor(c['seconds'],dtype=torch.float32)
            require(len(sec)==len(frame_rows[-1]) and 0<len(sec)<=30,'Frame time alignment')
            times.append((sec-sec.min())/(sec.max()-sec.min()).clamp_min(1))
        pad = torch.nn.utils.rnn.pad_sequence
        frames = pad(frame_rows,batch_first=True)
        valid = torch.arange(frames.shape[1])[None,:] < torch.tensor(list(map(len,frame_rows)))[:,None]
        meta = self.data['meta'][i,:n]
        return dict(frames=frames, valid=valid, frame_time=pad(times,batch_first=True),
            clip_time=meta[:,1:3], caption=normalize(self.data['clips'][i,:n].float()),sig=sig,qwen=qwen,
            keep=torch.arange(n)<2, rank_score=meta[:,[3,0]])

    def ids(self,u):
        return self.data['ids'][self.index[u]]

    def verify_order(self,rows):
        for u,row in rows.items():
            require(self.ids(u)==row['ids'],f'Scored candidate order differs from Bank for {u}')

def alternatives(f):
    image = (f['frames']@f['sig'].T).masked_fill(~f['valid'][:,:,None],-torch.inf).amax((1,2))
    return ((image+(f['caption']@f['qwen'].T).amax(1))/2).tolist()

def e1_scores(bank,uids):
    import importlib.util
    path = HERE.parent/'d4_pilot_20261129/vendor/policies.py'
    spec = importlib.util.spec_from_file_location('archived_e1',path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    require(sha(E1)==RULES['e1_sha256'],'Frozen E1 mismatch')
    model = mod.Policy(2560,256).eval()
    model.load_state_dict(torch.load(E1,map_location='cpu',weights_only=True)['state'])
    result = {}
    with torch.inference_mode():
        for batch in range(0,len(uids),32):
            us = uids[batch:batch+32]
            ix = [bank.index[u] for u in us]
            d = bank.data
            scores = model(d['q'][ix],d['clips'][ix].float(),d['meta'][ix],d['valid'][ix])
            for u,s in zip(us,scores):
                result[u] = list(mod.select(s[:len(bank.ids(u))],'C',2))
    return result
