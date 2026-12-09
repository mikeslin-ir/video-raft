"""Join original retrieval vectors by text fingerprint, video, clip and UID."""
import json
from pathlib import Path
import numpy as np
import torch

from envstudy import ART, INPUT, questions, save
from retrieval import Corpus
from data_script.construct_evidence import gold_ids


def prepare():
    if (ART/'data.json').is_file():
        return
    corpus = Corpus()
    report = {}
    for split, group in corpus.splits.items():
        top = questions(split)
        with (INPUT/f'{split}-top32.jsonl').open() as f:
            ranks = {r['uid']: r for r in map(json.loads, f)}
        uids = [q['uid'] for q in group]
        assert set(top) == set(uids) == set(ranks)
        n = len(uids)
        q = torch.empty((n,2560))
        clips = torch.zeros((n,32,2560),dtype=torch.float16)
        valid = torch.zeros((n,32),dtype=torch.bool)
        gold = torch.zeros_like(valid)
        meta = torch.zeros((n,32,4))
        ids, depths = [], []
        for i, uid in enumerate(uids):
            row = top[uid]
            vid = row['video_id']
            catalog = corpus.pool[vid]
            mapping = {c['clip_id']: j for j,c in enumerate(catalog)}
            picks = ranks[uid]['candidates']
            order = [c['clip_id'] for c in picks]
            assert ranks[uid]['video_id']==vid and [c['rank'] for c in picks]==list(range(1,len(order)+1))
            assert order[:8]==[e['clip_id'] for e in row['evidence']]
            assert len(set(order))==len(order)==min(32,len(catalog))
            labels = set(gold_ids(row,catalog))
            assert labels==set(row['gold_evidence_ids'])
            ix = [mapping[k] for k in order]
            ids.append(order)
            m = len(order)
            depths.append(m)
            q[i] = torch.from_numpy(corpus.vector(row))
            clips[i,:m] = torch.from_numpy(np.load(corpus.doc(vid),mmap_mode='r')[ix])
            valid[i,:m] = True
            gold[i,:m] = torch.tensor([k in labels for k in order])
            meta[i,:m] = torch.tensor([[p['score'],catalog[j]['start_time'],catalog[j]['end_time'],r]
                                        for r,(p,j) in enumerate(zip(picks,ix))])
        meta[:,:,1:3] /= meta[:,:,2].amax(1)[:,None,None].clamp_min(1)
        meta[:,:,3] /= (valid.sum(1)-1)[:,None]
        path = ART/f'features-{split}.pt'
        torch.save(dict(uids=uids,q=q,clips=clips,valid=valid,meta=meta,ids=ids,gold=gold),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        report[split] = dict(n=n,short=sum(m<32 for m in depths),min_depth=min(depths),
                             masked=int((~valid).sum()),gold_in_pool=int(gold.any(1).sum()),
                             top8_order_matches=n)
        print(split,report[split],flush=True)
    save(ART/'data.json',report)


class Data:
    def __init__(self, split, K=32):
        assert K==32
        self.split = split
        self.__dict__.update(torch.load(ART/f'features-{split}.pt',weights_only=True,mmap=True))
        self.ids = list(map(tuple,self.ids))

    def inputs(self, ix):
        return self.q[ix],self.clips[ix].float(),self.meta[ix],self.valid[ix]
