"""Sealed validation and gated CG test inference using the training feature layout."""
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from v5_common import check, sha, s7, s7_freeze
from region_layout_v5 import complete, shard_path, video_jobs


def test_matrix(rows, ranks, stage='test'):
    from s7_features import cached_cg
    split = 'test' if stage == 'test' else 'val'
    path = s7.DB/f'evidence-{split}.npz'
    check(sha(path) == s7_freeze()['files'][str(path)], 'Test engineered features changed')
    return cached_cg(stage, rows, ranks)


class TestBank:
    def __init__(self, rows, ranks, clips, fit, cards, stage='test'):
        from evaluation_v5 import decision
        from reader_v5 import hardware
        from s7_features import texts, required_texts, vectors
        from fit_clue import center
        check(stage in ('test','sealed'), 'Invalid feature split')
        if stage == 'test':
            decision()
        self.stage = stage
        self.rows, self.ranks, self.clips = rows, ranks, clips
        self.queries, self.sentences = texts(rows, clips)
        needs = required_texts(self.queries,self.sentences)
        self.text = {n:vectors(n,need,True) for n,need in needs.items()}
        check(all(self.text[n].keys()==need for n,need in needs.items()), 'Missing test embeddings')
        rel, valid = test_matrix(rows,ranks,stage)
        self.standard = center(rel.astype(float),valid)[0]/fit['sd']
        self.scale = fit['a']
        self.s1 = fit['slope']*self.standard[:,:,0]+self.standard[:,:,1:]@fit['weights']
        self.index = {u:i for i,u in enumerate(sorted(rows))}
        split = 'test' if stage == 'test' else 'val'
        self.bank = torch.load(s7.BASE/f'clip_selector_20261128/features-{split}.pt',map_location='cpu',
                               mmap=True, weights_only=True)
        self.pos = {u:i for i,u in enumerate(self.bank['uids'])}
        check(self.index.keys()<=self.pos.keys() and (stage!='test' or self.index.keys()==self.pos.keys()),
              'CG feature bank UID drift')
        jobs = video_jobs(clips)
        missing = [job for job in jobs if not complete(job,stage)]
        hardware().launch_workers(stage+'/regions','reader',missing,cards)
        check(all(complete(job,stage) for job in missing), 'Missing region video')
        self.spans = {}
        for video, entries in jobs:
            start = 0
            for cid, names in entries:
                end = start+len(names)
                self.spans[cid] = video, slice(start,end)
                start = end

    @lru_cache(3)
    def shard(self, video):
        return np.load(shard_path(video,self.stage), mmap_mode='c', allow_pickle=False)

    def images(self, cid):
        video, span = self.spans[cid]
        return torch.from_numpy(self.shard(video)[span]).float()

    def embed(self, name, role, texts):
        raw = np.stack([np.frombuffer(self.text[name][role,t],'<f2') for t in texts])
        tensor = torch.from_numpy(raw).float()
        check(torch.isfinite(tensor).all() and (tensor.norm(dim=-1)>0).all(), 'Invalid test embedding')
        return F.normalize(tensor)

    def features(self,u):
        i,j = self.index[u], self.pos[u]
        ids = [r['clip_id'] for r in self.ranks[u]]
        check(self.bank['ids'][j]==ids and self.bank['valid'][j].sum()==len(ids),'Test clip identity')
        n = len(ids)
        words = self.queries[u]
        qs = [words[0],*words[1+len(self.rows[u]['options']):]]
        qwen = self.embed('qwen','query',qs)
        caps = [self.embed('qwen','document',self.sentences[c]) for c in ids]
        images = [self.images(c) for c in ids]
        lengths = torch.tensor([len(x) for x in images])[:,None]
        t = torch.arange(lengths.max())[None,:]
        lens = torch.tensor([len(x) for x in caps])[:,None]
        return dict(rank=torch.arange(n), valid=t<lengths, time=t/(lengths-1).clamp_min(1),
                    images=F.normalize(pad_sequence(images,batch_first=True),dim=-1),
                    sentences=pad_sequence(caps,batch_first=True), sentence_valid=torch.arange(lens.max())<lens,
                    joint_sig=self.embed('siglip','query',qs), stem_qwen=qwen[0],joint_qwen=qwen[1:],
                    standard=torch.from_numpy(self.standard[i,:n]).float(), s1=torch.from_numpy(self.s1[i,:n]), scale=self.scale,
                    caption=F.normalize(self.bank['clips'][j,:n].float()),meta=self.bank['meta'][j,:n])
