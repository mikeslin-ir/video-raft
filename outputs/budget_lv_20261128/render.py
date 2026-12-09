"""Budgeted selectors. The solver sees clips in display order and paths in time order."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import sqlite3
import numpy as np
import torch
from paths import *
from candidates import Candidates, CFG, TOP32
from vendor.evidence import frame_evidence, evenly, distance
from vendor.policies import Selector
from vendor.siglip import inputs
from vendor.utils.frame_inference import saved_frame_timestamps

@dataclass(frozen=True)
class Cell:
    bench: str
    clips: str
    frames: str
    k: int
    m: int
    model: str = 'nb-s42'

    @property
    def name(self):
        return f'{self.bench}-{self.model}-{self.clips}-{self.frames}-k{self.k}-m{self.m}'

CLIP_POLICIES = {'retriever':'retriever', 'E':'C', 'E-free':'score'}

def cells(part, optional=False, base=False, lv_e_free=False):
    out = []
    if part in ('both','lv'):
        for model in (('nb-s42','base') if base else ('nb-s42',)):
            out.extend(Cell('lv',src,stage,8,6,model) for src in (CLIP_POLICIES if lv_e_free else ('retriever','E'))
                       for stage in (('even','F1','SigLIP') if optional else ('even','F1')))
    if part in ('both','cg'):
        out.extend(Cell('cg',src,'even',k,6) for k in CFG['clip_budgets'] for src in (*CLIP_POLICIES,'gold'))
        out.extend(Cell('cg','retriever',stage,8,m) for m in CFG['frame_budgets'] for stage in ('even','SigLIP','F1'))
        out.extend(Cell('cg','gold','clue',8,m) for m in CFG['frame_budgets'])
    return out

def shard(video):
    return hashlib.sha256(video.encode()).digest()[0]%2

def lv_db(i):
    return ART/'lv'/f'siglip-{i}.sqlite'

@lru_cache(None)
def seconds(paths):
    return tuple(map(int,saved_frame_timestamps(dict(frame_paths=paths))))

class FeatureReader:
    def __init__(self,bench,fixture=False):
        self.bench = bench
        self.fixture = fixture
        self.connections = {}

    @lru_cache(4096)
    def vectors_for(self,table,keys,video):
        if self.fixture and self.bench=='lv':
            # Only the fake LV feature provider uses synthetic vectors.
            return np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(k.encode()).digest()[:8],'big'))
                             .normal(size=1152).astype(np.float16) for k in keys])
        dbpath = (F_DIR/'siglip/features/test.sqlite' if self.bench=='cg' else lv_db(shard(video)))
        if dbpath not in self.connections:
            self.connections[dbpath] = sqlite3.connect(dbpath.as_uri()+'?mode=ro&immutable=1',uri=True)
        conn = self.connections[dbpath]
        vals = dict(conn.execute(f"SELECT id,vec FROM {table} WHERE id IN ({','.join('?' for _ in keys)})",keys))
        return np.stack([np.frombuffer(vals[k],dtype='<f2') for k in keys])

    def vectors(self,p):
        vid = p.row['video_id']
        images = np.concatenate([self.vectors_for('images',tuple(e['paths']),vid) for e in p.groups])
        question = self.vectors_for('question_options',(p.uid,),vid)[0]
        return torch.from_numpy(images).float(),torch.from_numpy(question).float(),None

class FramePool:
    def __init__(self,row,items,catalog):
        self.uid,self.row = row['uid'],row
        self.groups = []
        self.seconds,self.slots,self.positions,self.ranks = [],[],[],[]
        for slot,e in enumerate(items):
            c = catalog[e['clip_id']]
            paths = tuple(c['frame_files'])
            ts = seconds(paths)
            assert all(a<b for a,b in zip(ts,ts[1:]))
            self.groups.append(dict(paths=paths,seconds=ts))
            self.seconds.extend(ts)
            self.slots.extend([slot]*len(ts))
            self.positions.extend(range(len(ts)))
            self.ranks.extend([4]*len(ts))

class Renderer:
    def __init__(self,bench,fixture=False):
        self.bench = bench
        self.candidates = Candidates(bench)
        self.rows = indexed(D4 if bench=='lv' else SPLIT/'inputs/test-top8.jsonl')
        self.gold = indexed(D2 if bench=='lv' else SPLIT/'inputs/test-gold-V0.jsonl')
        self.ranks = indexed(TOP32 if bench=='lv' else SPLIT/'inputs/test-top32.jsonl')
        relevant = {c for cs in self.candidates.data['ids'] for c in cs}
        relevant.update(e['clip_id'] for r in self.gold.values() for e in r['evidence'])
        src = LV if bench=='lv' else CODE.parent/'cgbench/simple_frames'
        self.catalog = {c['clip_id']:c for c in rows(src/'evidence_pool.jsonl') if c['clip_id'] in relevant}
        assert self.catalog.keys()==relevant and self.rows.keys()==self.ranks.keys()==self.candidates.index.keys()
        self.provider = FeatureReader(bench,fixture)
        path = F_DIR/'siglip/checkpoints'/F_ID/'best.pt'
        assert sha(path)==CFG['f_sha256']
        self.f1 = Selector(1152,read(CODE/'vendor/frame.json')).eval().requires_grad_(False)
        self.f1.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))

    def gold_ids(self,u):
        if self.bench=='cg':
            return set(self.rows[u]['gold_evidence_ids'])
        return {e['clip_id'] for e in self.gold[u]['evidence']} if u in self.gold else None

    @torch.inference_mode()
    def row(self,u,cell,ids=None,view=None):
        r = self.rows[u]
        if cell.clips=='gold':
            r = self.gold[u]
            items = r['evidence'][:cell.k]
        else:
            if ids is None:
                ids = self.candidates.pick(u,cell.k, CLIP_POLICIES[cell.clips])
            ranks = [c for c in self.ranks[u]['candidates'] if c['clip_id'] in set(ids)]
            assert [c['clip_id'] for c in ranks]==list(ids)
            if list(ids)==[e['clip_id'] for e in r['evidence'][:len(ids)]]:
                items = r['evidence'][:len(ids)]
            else:
                items = [dict(frame_evidence(self.catalog[c['clip_id']],i),
                              retrieval_rank=c['rank'],retrieval_score=c['score']) for i,c in enumerate(ranks,1)]
        p = FramePool(r,items,self.catalog)
        if cell.frames in ('SigLIP','F1'):
            x = inputs(self.provider,p,'cpu')
            scores = self.f1(**x) if cell.frames=='F1' else x['images'] @ x['question']
        offset = 0
        evidence = []
        for i,(e,g) in enumerate(zip(items,p.groups,strict=True)):
            paths,ts = g['paths'],g['seconds']
            if cell.frames in ('even','clue'):
                selected = frame_evidence(self.catalog[e['clip_id']],i+1,cell.m)['frame_paths']
                if cell.frames=='clue':
                    distances = [distance(t,r['clue_intervals']) for t in ts]
                    hits = [j for j,d in enumerate(distances) if d<=.5]
                    if hits:
                        near = sorted((j for j,d in enumerate(distances) if d>.5),key=distances.__getitem__)
                        idx = evenly(hits,cell.m)+near[:max(0,cell.m-len(hits))]
                        selected = [paths[j] for j in sorted(idx)]
            else:
                j = scores[offset:offset+len(paths)].argsort(descending=True,stable=True)[:cell.m]
                selected = [paths[t] for t in sorted(j.tolist())]
            offset += len(paths)
            evidence.append(dict(e,frame_paths=selected))
        return dict(r,evidence=evidence,source_uid=u,view=view or cell.name)
