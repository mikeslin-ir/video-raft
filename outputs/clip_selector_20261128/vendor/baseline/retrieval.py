"""Exact caption document fingerprints, original query encoder and stable within-video ranks."""
from collections import Counter, defaultdict
from functools import cached_property
from types import SimpleNamespace
import numpy as np
from study import *
from data_script.construct_evidence import (Embeddings, simple_clip_text, simple_query_text,
                                           simple_text_fingerprint, simple_video_results)

CONFIG = read(SRC/'retrieval_config.json')
MODEL = CONFIG['embedding_model']
LENGTH = CONFIG['embedding_max_length']
SNAPSHOT = (Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots'
            /'5cf2132abc99cad020ac570b19d031efec650f2b')
FEATURES = HERE.parent/'qa_grpo_qwen_s42_20261119_fInfvo'
TEST_FEATURES = HERE.parent/'qa_grpo_test_s42_20261120_uO4oQZ/test.pt'
ARCHIVES = [(FEATURES/'train.pt','cgbench_train_rag'),(FEATURES/'validation.pt','cgbench_validation_rag'),
            (TEST_FEATURES,'cgbench_rag')]
DIM = 2560

def valid(x,n):
    return x.shape==(n,DIM) and x.dtype==np.float32 and np.isfinite(x).all()

def write_array(path,array):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.save(f,array,allow_pickle=False)
    os.replace(f.name,path)

class Corpus:
    def __init__(self):
        self.splits = split_rows()
        self.q = {r['uid']:r for group in self.splits.values() for r in group}
        self.groups = defaultdict(list)
        for r in self.q.values():
            self.groups[r['video_id']].append(r)
        self.pool = defaultdict(list)
        for c in rows(SRC/'evidence_pool.jsonl'):
            if c['video_id'] in self.groups:
                self.pool[c['video_id']].append(c)
        self.paths = {}
        for vid in self.groups:
            clips = self.pool[vid]
            clips.sort(key=lambda c:(c['start_time'],c['clip_id']))
            fp = simple_text_fingerprint(MODEL,LENGTH,[simple_clip_text(c) for c in clips])
            self.paths[vid] = Path('embeddings')/(fp+'.npy')
            if not clips:
                raise ValueError(f'Missing video {vid}')

    @cached_property
    def archive(self):
        return {r['uid']:r for r in rows(SRC/'all.jsonl') if r['uid'] in self.q}

    def doc(self,vid):
        rel = self.paths[vid]
        return SRC/rel if (SRC/rel).is_file() else INPUT/rel

    def query_file(self,r):
        fp = simple_text_fingerprint(MODEL,LENGTH,[simple_query_text(r)])
        return INPUT/'queries'/(fp+'.npy')

    @cached_property
    def archived_vectors(self):
        import torch
        result = {}
        for path,name in ARCHIVES:
            manifest = META/'inputs'/(name+'.jsonl')
            pack = torch.load(path,weights_only=True,map_location='cpu')
            if pack['digest']!=digest(manifest) or pack['encoder']!=f'{SNAPSHOT}:qwen-text:{LENGTH}':
                raise ValueError(f'Incompatible query archive {path}')
            for r in rows(manifest):
                uid = r['uid']
                if uid in self.q:
                    assert simple_query_text(r)==simple_query_text(self.q[uid])
                    a = pack['query'][uid].numpy().reshape(1,-1)
                    assert valid(a,1)
                    result[uid] = a[0]
        return result

    def vector(self,r):
        if r['uid'] in self.archived_vectors:
            return self.archived_vectors[r['uid']]
        path = self.query_file(r)
        if path.exists():
            a = np.load(path,allow_pickle=False)
            if not valid(a,1):
                raise ValueError(f'Invalid query {path}')
            return a[0]

    def inventory(self):
        missing = []
        for vid,clips in self.pool.items():
            p = self.doc(vid)
            if not p.exists():
                missing.append(vid)
            elif not valid(np.load(p,mmap_mode='r',allow_pickle=False),len(clips)):
                raise ValueError(f'Invalid clip cache {p}')
        short = {v:len(c) for v,c in self.pool.items() if len(c)<32}
        missing_q = [r['uid'] for r in self.q.values() if self.vector(r) is None]
        return dict(videos=len(self.pool),clips=sum(map(len,self.pool.values())), missing_doc_videos=missing,
                    missing_docs=sum(len(self.pool[v]) for v in missing), archived_queries=len(self.archived_vectors),
                    missing_query_uids=missing_q, missing_queries=len(missing_q),short_videos=len(short),
                    short_questions=sum(len(self.groups[v]) for v in short),
                    rank_depth_histogram=dict(Counter(min(32,len(self.pool[r['video_id']])) for r in self.q.values())))

    def embed(self):
        model = None
        def encode(texts):
            nonlocal model
            if model is None:
                model = Embeddings(SimpleNamespace(embedding_model=str(SNAPSHOT),embedding_device='cuda:0',
                                    embedding_max_length=LENGTH,embedding_batch_size=4))
            a = model.encode(texts)
            if not valid(a,len(texts)):
                raise ValueError('Invalid encoder output')
            return a
        for vid,group in self.groups.items():
            if not self.doc(vid).exists():
                write_array(self.doc(vid),encode([simple_clip_text(c) for c in self.pool[vid]]))
            missing = [r for r in group if self.vector(r) is None]
            if missing:
                for r,a in zip(missing,encode([simple_query_text(r) for r in missing])):
                    write_array(self.query_file(r),a[None,:])

    def rank(self,vid,group):
        # Use the original function, including stable argsort and matvec precision.
        # The second pass needs up to 8 extra candidates when a pinned clip moves.
        clips = self.pool[vid]
        texts = [simple_query_text(r) for r in group]
        def cached(queries):
            assert queries==texts
            return np.stack([self.vector(r) for r in group])
        args = SimpleNamespace(embedding_model=MODEL,embedding_max_length=LENGTH,topk=[40],frames_per_clip=6,
                               out=self.doc(vid).parents[1])
        if not self.doc(vid).is_file():
            raise ValueError(f'Missing matrix for {vid}')
        return simple_video_results(args,clips,group,SimpleNamespace(encode=cached))

    def pinned(self,r):
        original = self.archive[r['uid']]['evidence']
        prefix = [dict(clip_id=e['clip_id'],rank=i,score=e['retrieval_score']) for i,e in enumerate(original,1)]
        seen = {c['clip_id'] for c in prefix}
        tail = [c for c in r['candidates'] if c['clip_id'] not in seen][:24]
        ranked = prefix+[dict(c,rank=i) for i,c in enumerate(tail,9)]
        assert len(ranked)==len({c['clip_id'] for c in ranked})==min(32,len(self.pool[r['video_id']]))
        return dict(uid=r['uid'],video_id=r['video_id'],candidates=ranked)
