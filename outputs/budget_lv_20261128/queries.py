"""Join the fingerprinted query archive and encode only missing instructed queries."""
from types import SimpleNamespace
import time
from paths import *

def prepare_queries():
    import numpy as np
    from vendor.evidence import simple_query_text, Embeddings
    cfg = read(ARCH/'protocol.json')
    archive = ARCH/'lvbench_query_vectors.npy'
    manifest = ARCH/'lvbench_queries.jsonl'
    assert sha(manifest)==cfg['datasets']['lvbench']['queries_sha256']
    assert sha(archive)==read(ARCH/'lvbench_ranking_report.json')['query_vectors_sha256']
    q = indexed(D4)
    archived = {}
    for r, vec in zip(rows(manifest), np.load(archive), strict=True):
        uid = r['uid']
        assert uid not in archived and r['video_id']==q[uid]['video_id'] and r['text']==simple_query_text(q[uid])
        archived[uid] = vec
    missing = [uid for uid in q if uid not in archived]
    folder = ART/'lv'
    path, receipt = folder/'queries.npy', folder/'queries.json'
    identity = dict(source=sha(D4), archive=sha(archive), model=cfg['embedding_snapshot'],uids=list(q))
    if receipt.exists():
        info = read(receipt)
        assert info['identity']==identity and sha(path)==info['sha256']
        return
    started = time.monotonic()
    if missing:
        engine = Embeddings(SimpleNamespace(embedding_model=cfg['embedding_snapshot'],embedding_device='cpu',
                                             embedding_batch_size=4, embedding_max_length=8192))
        for i in range(0,len(missing),4):
            batch = missing[i:i+4]
            archived.update(zip(batch,engine.encode([simple_query_text(q[u]) for u in batch]),strict=True))
    array = np.stack([archived[u] for u in q])
    assert array.shape==(1549,2560) and np.isfinite(array).all()
    with atomic(path) as temp, temp.open('wb') as stream:
        np.save(stream,array)
    elapsed = time.monotonic()-started
    save(receipt,dict(identity=identity,sha256=sha(path),missing=missing,cpu_seconds=elapsed))
    print('LV queries', len(q)-len(missing),'archived,',len(missing),'encoded on CPU in',elapsed,'s')
if __name__=='__main__':
    runtime()
    prepare_queries()
