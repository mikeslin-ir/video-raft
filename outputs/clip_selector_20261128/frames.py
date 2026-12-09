"""Render any eight frozen candidates through the pinned frame policy and V0 row builder."""
from functools import lru_cache
from io import BytesIO
import hashlib
import json

import torch
from envstudy import HERE, FRAME, VENDOR, config, questions, sha
from binding import baseline
from frame_data import pool, manifest
from frame_features import Features, inputs, dbpath
from training import prepare_model, top_indices, checkpoint_dirs
from options import permute
from data_script.construct_evidence import frame_evidence

STAGES = ('f1-const','f1-norank','simtopk','even')


@lru_cache(None)
def catalog():
    # Keep V0's original ordered JPEG inventory (including its short-clip sampler).
    return {c['clip_id']: c for c in baseline.rows(baseline.SRC/'evidence_pool.jsonl')}


def frame_config(stage):
    filename = ('f1-top8-norank-c68b58f31bd1feaa.json' if stage=='f1-norank'
                else 'f1-top8-133bf1b293f108a9.json')
    return baseline.read(VENDOR/'frame'/filename)


def norank_sha(folder):
    # The terminal F analysis receipt links to the test predictions, whose
    # receipt identifies the checkpoint chosen by validation.
    analysis = baseline.read(HERE.parent/'frame_selector_20261127'/'logs/siglip'/folder.name/'analysis-complete.json')
    test = FRAME/'siglip/predictions'/folder.name/'test'
    receipt = baseline.read(test/'top8-complete.json')
    selected = baseline.read(folder/'complete.json')['sha']
    if (receipt['f1']!=selected or receipt['predictions']['fs']!=analysis['inputs']['selector']['fs-top8']
            or receipt['predictions']['fs']!=sha(test/'fs-top8.json')):
        raise ValueError('Rank-free F chain receipts disagree on the selected checkpoint or test predictions')
    return selected


class FrameStage:
    def __init__(self, name):
        if name not in STAGES:
            raise ValueError(name)
        self.name = name
        self.cfg = frame_config(name)
        self.model = None
        self.weights = None
        if name.startswith('f1-'):
            path = checkpoint_dirs('siglip',self.cfg)[1]/'best.pt'
            expected = norank_sha(path.parent) if name=='f1-norank' else config()['frame_sha256']
            payload = path.read_bytes()
            self.weights = hashlib.sha256(payload).hexdigest()
            if self.weights!=expected:
                raise ValueError(f'Changed frame checkpoint {path}')
            self.model = prepare_model('siglip',self.cfg,'cpu').eval().requires_grad_(False)
            self.model.load_state_dict(torch.load(BytesIO(payload), weights_only=True,map_location='cpu'),strict=True)
            assert (self.model.rank is None)==(name=='f1-norank')

    @torch.inference_mode()
    def scores(self, x):
        if self.name=='simtopk':
            return x['images'] @ x['question']
        if self.name=='f1-const':
            meta = x['meta'].clone()
            meta[3].fill_(4)
            x = dict(x, meta=meta)
        return self.model(**x)

    def fingerprint(self, split):
        identity = [self.name, self.weights, self.cfg, renderer_digest(), data_digest(split,self.name!='even')]
        return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


@lru_cache(None)
def renderer_digest():
    from envstudy import HERE
    return [sha(p) for p in (HERE/'frames.py',HERE/'binding.py',*(VENDOR/'frame'/k for k in
            ('frame_features.py','training.py','policy.py','frame_data.py')))]


@lru_cache(None)
def data_digest(split, features):
    return [sha(manifest(split)), sha(dbpath('siglip',split)) if features else None]


class Renderer:
    def __init__(self, split):
        self.split = split
        self.store = baseline.read(manifest(split))
        self.ranks = {r['uid']: r['candidates'] for r in baseline.rows(baseline.view_path(split,'top32'))}
        self.features = None

    def make_pool(self, uid, ids):
        ordered = self.ranks[uid]
        chosen = set(ids)
        if len(chosen)!=8 or len(ids)!=8:
            raise ValueError('Expected eight different clips')
        candidates = [c for c in ordered if c['clip_id'] in chosen]
        if len(candidates)!=8:
            raise ValueError('Selected clip outside frozen candidates')
        entry = self.store['entries'][uid]
        if entry['top32'] != [c['clip_id'] for c in ordered]:
            raise ValueError(f'Frame inventory rank mismatch at {uid}')
        row = questions(self.split)[uid]
        if chosen == set(entry['top32'][:8]):
            evidence = row['evidence']
        else:
            evidence = [dict(frame_evidence(catalog()[c['clip_id']],slot),retrieval_rank=c['rank'],
                             retrieval_score=c['score']) for slot,c in enumerate(candidates,1)]
        source = dict(row,evidence=evidence)
        return pool(dict(entries={uid:{'selected':source}},clips=self.store['clips']), uid, 'selected')

    def x(self,p):
        if self.features is None:
            self.features = Features('siglip',self.split,False,'question_options')
        return inputs(self.features,p,'cpu')

    def row(self, uid, ids, stage, order, view=None):
        p = self.make_pool(uid,ids)
        if stage.name=='even':
            selected = p.v0()
        else:
            selected = top_indices(stage.scores(self.x(p)),p,stage.cfg)
        name = {'f1-const':'fs','f1-norank':'fs'}.get(stage.name,stage.name)
        row = p.choice(selected,view or (name+'-top8'))
        labels = sorted(row['options'])
        return permute(row,[labels.index(k) for k in order])
