"""Cache the Qwen question/options vector for the exact displayed train permutation."""
from envstudy import ART as HERE, questions as question_rows, config
from reward import balanced
from types import SimpleNamespace
import fcntl
import hashlib
import os
from pathlib import Path
import torch

MODEL = (Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/'
         '5cf2132abc99cad020ac570b19d031efec650f2b')


def epoch_vectors(uids,orders,epoch_seed):
    """Original retrieval scores stay pinned. Only the selector query changes with the display."""
    from data_script.construct_evidence import Embeddings
    texts = displayed_texts(uids,orders)
    signatures = {u:hashlib.sha256(t.encode()).hexdigest() for u,t in texts.items()}
    path = HERE/f'query-permutation-{epoch_seed}.pt'
    if path.exists():
        cached = torch.load(path,weights_only=True,map_location='cpu')
        if all(u in cached and cached[u][0]==signatures[u] for u in uids):
            return torch.stack([cached[u][1] for u in uids])
    with (HERE/f'queries-{epoch_seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        saved = torch.load(path,weights_only=True,map_location='cpu') if path.exists() else {}
        missing = [u for u in uids if u not in saved or saved[u][0]!=signatures[u]]
        if missing:
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
                raise RuntimeError('Dispatcher must prepare epoch query vectors on CPU before GPU admission')
            args = SimpleNamespace(embedding_batch_size=4,embedding_max_length=8192,
                                   embedding_device='cpu',embedding_model=str(MODEL))
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(min(12,len(os.sched_getaffinity(0))))
                with torch.random.fork_rng(devices=[]):
                    encoder = Embeddings(args)
                missing.sort(key=lambda u:len(texts[u]))
                for start in range(0,len(missing),32):
                    group = missing[start:start+32]
                    vectors = torch.from_numpy(encoder.encode([texts[u] for u in group]))
                    if not torch.isfinite(vectors).all():
                        raise ValueError('Nonfinite epoch query vectors')
                    saved.update({u:(signatures[u],v.clone()) for u,v in zip(group,vectors,strict=True)})
                    tmp = path.with_suffix('.tmp')
                    torch.save(saved,tmp)
                    tmp.replace(path)
                    print(f'CPU option vectors, seed {epoch_seed}: {len(saved)} cached',flush=True)
            finally:
                torch.set_num_threads(threads)
    return torch.stack([saved[u][1] for u in uids])



def smoke_uids():
    rows = question_rows('train')
    return sorted(rows,key=lambda u:len(rows[u]['question']) + sum(map(len,rows[u]['options'].values())))[:8]


def displayed_texts(uids, orders):
    from options import permute
    from data_script.construct_evidence import simple_query_text
    rows = question_rows('train')
    result = {}
    for u in uids:
        labels = sorted(rows[u]['options'])
        result[u] = simple_query_text(permute(rows[u],[labels.index(k) for k in orders[u]]))
    return result


def shard_file(seed, shard):
    return HERE / f'query-gpu-{seed}-{shard}.pt'


def encode_shard(cfg, shard):
    """Called only by the lease-verified query worker, before any solver starts."""
    from data_script.construct_evidence import Embeddings
    from devices import bound_index
    if bound_index() != 2+shard:
        raise RuntimeError('Query shard is bound to the wrong card')
    rows = question_rows('train')
    encoder = None
    for epoch in range(cfg['epochs']):
        seed = cfg['seed']+epoch
        orders = balanced(rows,seed)
        texts = displayed_texts(sorted(rows)[shard::2],orders)
        path = shard_file(seed,shard)
        cache = torch.load(path,weights_only=True) if path.exists() else {}
        missing = [u for u,t in texts.items() if u not in cache or cache[u][0]!=hashlib.sha256(t.encode()).hexdigest()]
        if missing and encoder is None:
            from devices import before_load
            before_load()
            encoder = Embeddings(SimpleNamespace(embedding_model=str(MODEL),embedding_device='cuda:0',
                                                 embedding_max_length=8192,embedding_batch_size=8))
        missing.sort(key=lambda u:len(texts[u]))
        for start in range(0,len(missing),64):
            batch = missing[start:start+64]
            vec = torch.from_numpy(encoder.encode([texts[u] for u in batch])).cpu()
            assert vec.shape==(len(batch),2560) and torch.isfinite(vec).all()
            cache.update({u:(hashlib.sha256(texts[u].encode()).hexdigest(),v.clone()) for u,v in zip(batch,vec,strict=True)})
            torch.save(cache,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)


class IncompleteQueries(ValueError):
    pass


def prepared_vectors(uids,orders,seed,smoke=False):
    paths = [HERE/f'query-permutation-{seed}.pt'] if smoke else [shard_file(seed,i) for i in (0,1)]
    store = {}
    for path in paths:
        store.update(torch.load(path,weights_only=True,map_location='cpu'))
    texts = displayed_texts(uids,orders)
    for u in uids:
        if u not in store or store[u][0]!=hashlib.sha256(texts[u].encode()).hexdigest():
            raise IncompleteQueries(f'Incomplete or stale displayed query for {u}')
    return torch.stack([store[u][1] for u in uids])


if __name__=='__main__':
    seed = config()['seed']
    epoch_vectors(smoke_uids(),balanced(question_rows('train'),seed),seed)
