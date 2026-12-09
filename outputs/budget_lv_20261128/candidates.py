"""Reconstruct within-video retrieval, pin archived prefixes like CG, and score E on CPU."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
import torch
from paths import *
from vendor.evidence import simple_clip_text, simple_text_fingerprint
from vendor.policies import Policy, select

CFG = read(CODE/'config.json')
CG_FEATURES = E_DIR.parents[1]/'features-test.pt'
LV_FEATURES = ART/'lv/features.pt'
TOP32 = ART/'lv/top32.jsonl'
PREP = ART/'lv/candidates.json'

def prepare():
    from queries import prepare_queries
    prepare_queries()
    q = indexed(D4)
    oracle = indexed(D2)
    assert set(q)-set(oracle)=={'3925'} and not oracle.keys()-q.keys()
    cfg = read(LV/'retrieval_config.json')
    inputs = [D4,D2,LV/'all.jsonl',LV/'clip_captions.jsonl',LV/'evidence_pool.jsonl',
              LV/'retrieval_config.json', ART/'lv/queries.npy', CODE/'candidates.py']
    identity = [sha(p) for p in inputs]
    if PREP.exists():
        receipt = read(PREP)
        if receipt['inputs']==identity:
            if any(sha(p)!=receipt[p.name] for p in (LV_FEATURES,TOP32)):
                raise ValueError('LV candidate receipt mismatch')
            return receipt
    by_video = defaultdict(list)
    caps = {c['clip_id']:c['caption'] for c in rows(LV/'clip_captions.jsonl')}
    for c in rows(LV/'evidence_pool.jsonl'):
        assert caps[c['clip_id']]==c['caption']
        by_video[c['video_id']].append(c)
    source = indexed(LV/'all.jsonl')
    docs = {}
    queries = torch.from_numpy(np.load(ART/'lv/queries.npy'))
    valid = torch.zeros(len(q),32,dtype=torch.bool)
    gold = torch.zeros_like(valid)
    clips = torch.zeros(len(q),32,2560,dtype=torch.float16)
    meta = torch.zeros(len(q),32,4)
    ids, records, raw_sets, raw_orders, selected = [], [], [], [], set()
    max_score_delta = 0.
    for i,(u,r) in enumerate(q.items()):
        vid = r['video_id']
        assert r['evidence']==source[u]['evidence'] and len(r['options'])==4
        if vid not in docs:
            catalog = sorted(by_video[vid],key=lambda c:(c['start_time'],c['clip_id']))
            fp = simple_text_fingerprint(cfg['embedding_model'],cfg['embedding_max_length'],[simple_clip_text(c) for c in catalog])
            matrix = np.load(LV/'embeddings'/(fp+'.npy'),mmap_mode='r')
            assert matrix.shape==(len(catalog),2560) and np.isfinite(matrix).all()
            docs[vid] = catalog,matrix,{c['clip_id']:j for j,c in enumerate(catalog)}
        catalog,matrix,lookup = docs[vid]
        scores = matrix @ queries[i].numpy()
        order = np.argsort(-scores,kind='stable').tolist()
        prefix = [lookup[e['clip_id']] for e in r['evidence']]
        assert len(prefix)==min(8,len(order)) and len(set(prefix))==len(prefix)
        diff = max(abs(float(scores[j])-e['retrieval_score']) for j,e in zip(prefix,r['evidence']))
        max_score_delta = max(diff,max_score_delta)
        raw = order[:len(prefix)]
        if raw!=prefix:
            raw_orders.append(u)
        if set(raw)!=set(prefix):
            raw_sets.append(dict(uid=u,raw=[catalog[j]['clip_id'] for j in raw],
                                 archived=[catalog[j]['clip_id'] for j in prefix],max_score_delta=diff))
        # Archived BF16 query reruns have known score jitter. Preserve both original
        # ranks AND scores in the prefix, the exact CG feature construction convention.
        ranked = (prefix+[j for j in order if j not in prefix])[:32]
        keys = [catalog[j]['clip_id'] for j in ranked]
        assert keys[:8]==[e['clip_id'] for e in r['evidence']]
        n = len(ranked)
        selected.update(keys)
        labels = {e['clip_id'] for e in oracle[u]['evidence']} if u in oracle else set()
        valid[i,:n] = True
        gold[i,:n] = torch.tensor([c in labels for c in keys])
        clips[i,:n] = torch.from_numpy(matrix[ranked])
        meta[i,:n] = torch.tensor([[r['evidence'][t]['retrieval_score'] if t<len(prefix) else float(scores[j]),
                                    catalog[j]['start_time'], catalog[j]['end_time'], t] for t,j in enumerate(ranked)])
        ids.append(keys)
        records.append(dict(uid=u,video_id=vid,candidates=[dict(clip_id=c,rank=j+1,score=float(meta[i,j,0]))
                            for j,c in enumerate(keys)]))
    # Match the published old diagnostic on its exact 1,460 UIDs and limit
    # numerical drift on the 89 CPU queries to the same observed envelope.
    archived = read(ARCH/'lvbench_ranking_report.json')
    known = set(indexed(ARCH/'lvbench_queries.jsonl'))
    assert len(known)==archived['questions']
    assert sum(u in known for u in raw_orders)==len(known)-archived['exact_original_top8_order']
    swapped = sum(len(set(r['raw'])-set(r['archived'])) for r in raw_sets if r['uid'] in known)
    assert abs(1-swapped/(8*len(known))-archived['original_top8_set_overlap'])<1e-8
    assert max_score_delta<=archived['max_original_top8_score_difference']+1e-6
    meta[:,:,1:3] /= meta[:,:,2].amax(1)[:,None,None].clamp_min(1)
    meta[:,:,3] /= (valid.sum(1)-1).clamp_min(1)[:,None]
    with atomic(TOP32) as temp, temp.open('w') as f:
        for r in records:
            f.write(json.dumps(r)+'\n')
    with atomic(LV_FEATURES) as p:
        torch.save(dict(uids=list(q),q=queries,clips=clips,valid=valid,meta=meta,ids=ids,gold=gold),p)
    frames = sum(len(c['frame_files']) for group in by_video.values() for c in group if c['clip_id'] in selected)
    receipt = dict(inputs=identity,frames=frames,clips=len(selected),n=len(q),raw_set_mismatches=raw_sets,
                   raw_order_mismatches=raw_orders,max_score_delta=max_score_delta,published_mismatches=0,
                   **{p.name:sha(p) for p in (LV_FEATURES,TOP32)})
    save(PREP,receipt)
    print('LV raw top8 set/order mismatches',len(raw_sets),len(raw_orders),'max score delta',max_score_delta,
          'published ordered mismatches 0 /',len(q),'full exceptions',PREP)
    return receipt

class Candidates:
    def __init__(self, bench):
        self.data = torch.load(CG_FEATURES if bench=='cg' else LV_FEATURES,mmap=True,weights_only=True,map_location='cpu')
        self.index = {u:i for i,u in enumerate(self.data['uids'])}
        path = E_DIR/'best.pt'
        assert sha(path)==CFG['e_sha256']
        model = Policy(2560,256).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state'])
        d = self.data
        with torch.inference_mode():
            self.scores = torch.cat([model(d['q'][ix],d['clips'][ix].float(),d['meta'][ix],d['valid'][ix])
                                     for ix in torch.arange(len(self.index)).split(32)])

    def pick(self,uid,k,policy):
        i = self.index[uid]
        ids = self.data['ids'][i]
        assert policy in ('retriever','score','C')
        k = min(k,len(ids))
        if policy=='retriever':
            return ids[:k]
        return [ids[j] for j in select(self.scores[i,:len(ids)],policy,k)]

if __name__=='__main__':
    runtime()
    prepare()
