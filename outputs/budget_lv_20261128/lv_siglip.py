"""Private, transactionally resumed per-video shards of the frozen SigLIP feature store."""
from contextlib import closing
import sqlite3
from paths import *
from render import shard, lv_db
from candidates import TOP32
from vendor import siglip

def identity():
    return [sha(TOP32),sha(D4),sha(LV/'evidence_pool.jsonl'),sha(CODE/'vendor/siglip.py'),str(siglip.MODELS['siglip'])]

def completed(i):
    path = lv_db(i)
    receipt = path.with_suffix('.json')
    if not receipt.exists():
        return False
    r = read(receipt)
    if r['identity']!=identity() or r['sha256']!=sha(path):
        raise ValueError(f'Changed SigLIP shard {i}')
    return True

def extract(i):
    from admission_gate import require_worker
    require_worker()
    ranks = [r for r in rows(TOP32) if shard(r['video_id'])==i]
    clips = {c['clip_id'] for r in ranks for c in r['candidates']}
    images = sorted({p for c in rows(LV/'evidence_pool.jsonl') if c['clip_id'] in clips for p in c['frame_files']})
    text = {u:siglip.question_texts(r)['question_options'] for u,r in indexed(D4).items() if shard(r['video_id'])==i}
    path = output(lv_db(i))
    expected = identity()
    model = None
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS meta(signature TEXT)')
            old = db.execute('SELECT signature FROM meta').fetchall()
            if not old:
                db.execute('INSERT INTO meta VALUES (?)',(json.dumps(expected),))
            elif old!=[(json.dumps(expected),)]:
                raise ValueError('SigLIP shard identity changed')
        for table,keys in [('images',images),('question_options',sorted(text))]:
            with db:
                db.execute(f'CREATE TABLE IF NOT EXISTS {table}(id TEXT PRIMARY KEY,vec BLOB NOT NULL)')
            have = {k for k, in db.execute(f'SELECT id FROM {table}')}
            assert have<=set(keys)
            missing = [k for k in keys if k not in have]
            if not missing:
                continue
            if model is None:
                model = siglip.Frozen('siglip','cuda:0')
            stream = (siglip.image_vectors(model,missing,'siglip',4) if table=='images' else
                      ((batch,model.texts([text[k] for k in batch])[0]) for batch in siglip.batches(missing,32)))
            for batch,raw in stream:
                vec = siglip.normalized(raw)
                assert vec.shape==(len(batch),1152)
                with db:
                    db.executemany(f'INSERT INTO {table} VALUES (?,?)',((k,v.tobytes()) for k,v in zip(batch,vec,strict=True)))
            assert db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]==len(keys)
    save(path.with_suffix('.json'),dict(identity=expected,sha256=sha(path),images=len(images),texts=len(text)))
