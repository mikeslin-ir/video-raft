"""Resumable split stores. Encoder-check's read-only val store is an input cache."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
import multiprocessing as mp
import os
from functools import lru_cache
import time
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from binding import ENCODERS, digest, read, run_dir
from common import DATA as OLD_DATA, LIMIT, MODELS, VARIANTS
from features import Frozen, batches, lengths, normalized, processor
from frame_data import manifest


def dbpath(encoder, split):
    return run_dir(encoder) / 'features' / (split + '.sqlite')


def signature(encoder, split):
    return json.dumps([digest(manifest(split)), str(MODELS[ENCODERS[encoder][0]]), 'normalized-f16-v1'])


# Keep the existing question table so interrupted and completed v1 stores can resume.
TEXT_TABLES = {'question': 'questions', 'question_options': 'question_options'}


def question_texts(q):
    # encoder_check/pools.build formats these inline, inside its validation pool loop.
    question = q['question'].strip()
    options = ' '.join(f'{k}. {q["options"][k]}' for k in sorted(q['options']))
    return dict(zip(VARIANTS, (question, f'{question} Options: {options}'), strict=True))


def text_sources(store):
    sources = {table: {} for table in TEXT_TABLES.values()}
    for uid, entry in store['entries'].items():
        for variant, text in question_texts(entry['q']).items():
            sources[TEXT_TABLES[variant]][uid] = text
    return sources


def truncation_counts(key, sources):
    proc = processor(key)
    return {variant: sum(n > LIMIT[key] for batch in batches(list(sources[table].values()), 128)
                         for n in lengths(proc, batch))
            for variant, table in TEXT_TABLES.items()}


def import_val(db, store, sources, key):
    source = OLD_DATA / (key+'.sqlite')
    if not source.is_file():
        return
    with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True) as old:
        meta = dict(old.execute('SELECT k,v FROM metadata'))
        expected = [digest(OLD_DATA/'val.json'), str(MODELS[key]), False, 'normalized-f16-v1']
        if 'signature' not in meta or json.loads(meta['signature']) != expected:
            return
        archived = read(OLD_DATA/'val.json')
        archived_texts = {q['uid']: dict(zip(VARIANTS, q['texts'], strict=True))
                          for q in archived['questions']}
        assert set(archived['paths']).issubset(p for c in store['clips'].values() for p in c['paths'])
        db.executemany('INSERT OR IGNORE INTO images VALUES (?,?)', old.execute('SELECT path,feature FROM images'))
        for variant, table in TEXT_TABLES.items():
            rows = old.execute('SELECT uid,feature FROM texts WHERE variant=?', (variant,))
            matching = ((uid, vec) for uid, vec in rows if uid in sources[table]
                        and sources[table][uid] == archived_texts[uid][variant])
            db.executemany(f'INSERT OR IGNORE INTO {table} VALUES (?,?)', matching)


class ImageBatch:
    """Decode and preprocess in CPU workers with the pinned slow HF processor."""
    def __init__(self, key):
        self.key = key
        self.proc = None

    def __call__(self, paths, pixels=None):
        if self.proc is None:
            self.proc = processor(self.key).image_processor
        # Bound temporary RGB and float32 arrays per decoder. Match Frozen's fp16 input.
        offset = 0
        for group in batches(paths, 16):
            images = []
            for path in group:
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
            block = self.proc(images=images, return_tensors='pt')['pixel_values']
            if pixels is None:
                pixels = torch.empty((len(paths), *block.shape[1:]), dtype=torch.float16)
            pixels[offset:offset+len(group)].copy_(block)
            offset += len(group)
        return paths, pixels


def init_decoder(key, buffers, shape):
    # Spawned decoder processes own no CUDA context, DB connection or GPU lease.
    global decoder, slots
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(1)
    decoder = ImageBatch(key)
    slots = [torch.from_numpy(np.frombuffer(buf, dtype=np.float16).reshape(shape)) for buf in buffers]


def decode_into(slot, paths):
    decoder(paths, slots[slot][:len(paths)])


def image_loader(paths, key, workers, pin=True):
    size, side = (256,224) if key == 'clip' else (128,384)
    chunks = iter(batches(paths, size))
    if not workers:
        decode = ImageBatch(key)
        for names in chunks:
            _, pixels = decode(names)
            yield names, pixels.pin_memory() if pin else pixels
        return

    # Only small path lists cross the process pipes. One fixed shared batch per
    # outstanding task bounds RAM. Copy to pinned host memory before recycling.
    ctx = mp.get_context('spawn')
    count = min(workers, (len(paths)+size-1)//size)
    if not count:
        return
    shape = (size, 3, side, side)
    buffers = [ctx.RawArray('H', int(np.prod(shape))) for _ in range(count)]
    slots = [torch.from_numpy(np.frombuffer(buf, dtype=np.float16).reshape(shape)) for buf in buffers]
    with ProcessPoolExecutor(count, mp_context=ctx, initializer=init_decoder,
                             initargs=(key,buffers,shape)) as pool:
        pending = {}
        def submit(slot):
            names = next(chunks, None)
            if names:
                future = pool.submit(decode_into, slot, names)
                pending[future] = (slot,names)
        for slot in range(count):
            submit(slot)
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                future.result()
                slot,names = pending.pop(future)
                pixels = slots[slot][:len(names)]
                yield names, pixels.pin_memory() if pin else pixels
                submit(slot)


@torch.inference_mode()
def image_vectors(frozen, paths, key, workers):
    for names, pixels in image_loader(paths, key, workers):
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            features = frozen.model.get_image_features(pixel_values=pixels.to(frozen.device, non_blocking=True))
        yield names, features.float().cpu().numpy()


def extract(encoder, split, caption, make_encoder=None, *, shard=0, shards=1, num_workers=12,
            encode_images=image_vectors):
    if not 0 <= shard < shards or num_workers < 0:
        raise ValueError('Invalid extraction shard or worker count')
    key, width = ENCODERS[encoder]
    path = dbpath(encoder,split)
    path.parent.mkdir(exist_ok=True,parents=True)
    store = read(manifest(split))
    paths = [p for c in store['clips'].values() for p in c['paths']]
    assert len(set(paths)) == len(paths)
    sources = {'images': paths, **text_sources(store)}
    if caption:
        sources['captions'] = {i:c['caption'] for i,c in store['clips'].items()}
    frozen = None
    stats = dict(split=split, shard=shard, images=0, image_seconds=0.)
    with closing(sqlite3.connect(path, timeout=300)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)')
            for table in ('images', *TEXT_TABLES.values(), 'captions'):
                db.execute(f'CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, vec BLOB NOT NULL)')
            sig = signature(encoder,split)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('signature',?)",(sig,))
            meta = dict(db.execute('SELECT k,v FROM meta'))
            if meta['signature'] != sig:
                raise ValueError('Feature manifest or encoder changed')
            if 'complete' in meta and 'truncated' in meta and (not caption or 'caption' in meta):
                stats['truncated'] = json.loads(meta['truncated'])
                return stats
            if split == 'val' and 'val_text_variants_imported' not in meta:
                import_val(db,store,sources,key)
                db.execute("INSERT INTO meta VALUES ('val_text_variants_imported','1')")
        for table, values in sources.items():
            ids = sorted(values)
            # Partition before filtering committed rows so retries stay disjoint.
            ids = ids[len(ids)*shard//shards:len(ids)*(shard+1)//shards]
            have = {i for i, in db.execute(f'SELECT id FROM {table}')}
            missing = [i for i in ids if i not in have]
            if not missing:
                continue
            if frozen is None:
                frozen = make_encoder(key) if make_encoder else Frozen(key,'cuda:0')
            if table == 'images':
                started = time.monotonic()
                stream = encode_images(frozen, missing, key, num_workers)
            else:
                stream = ((batch, frozen.texts([values[i] for i in batch])[0]) for batch in batches(missing,32))
            written = 0
            for batch, raw in stream:
                vectors = normalized(raw)
                assert vectors.shape == (len(batch),width)
                with db:
                    db.executemany(f'INSERT INTO {table} VALUES (?,?)', ((i,v.tobytes()) for i,v in zip(batch,vectors)))
                written += len(batch)
                if table == 'images' and (written == len(missing) or written % 8192 == 0):
                    elapsed = time.monotonic() - started
                    print(f'{split} shard {shard+1}/{shards} committed {written}/{len(missing)} new images, '
                          f'{written/elapsed:.1f} images/s', flush=True)
            assert written == len(missing)
            if table == 'images':
                stats.update(images=written, image_seconds=time.monotonic()-started)
        # Whichever process completes the last shard publishes the split atomically.
        with db:
            db.execute('BEGIN IMMEDIATE')
            complete = all(db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] == len(values)
                           for t, values in sources.items())
            if complete:
                counts = (json.loads(meta['truncated']) if 'truncated' in meta
                          else truncation_counts(key, sources))
                db.execute("INSERT OR REPLACE INTO meta VALUES ('truncated',?)", (json.dumps(counts),))
                stats['truncated'] = counts
                db.execute("INSERT OR REPLACE INTO meta VALUES ('complete','1')")
                if caption:
                    db.execute("INSERT OR REPLACE INTO meta VALUES ('caption','1')")
    return stats


class Features:
    def __init__(self, encoder, split, caption, text_variant='question_options'):
        self.question_table = TEXT_TABLES[text_variant]
        self.db = sqlite3.connect(dbpath(encoder,split).as_uri()+'?mode=ro', uri=True)
        meta = dict(self.db.execute('SELECT k,v FROM meta'))
        if meta.get('signature') != signature(encoder,split) or 'complete' not in meta or 'truncated' not in meta or (caption and 'caption' not in meta):
            self.db.close()
            raise RuntimeError('Run the features stage with this configuration first')
        self.truncated = json.loads(meta['truncated'])
        self.caption = caption
        self.width = ENCODERS[encoder][1]

    @lru_cache(16384)
    def clip(self, paths):
        placeholders = ','.join('?' for _ in paths)
        values = dict(self.db.execute(f'SELECT id,vec FROM images WHERE id IN ({placeholders})',paths))
        return np.stack([np.frombuffer(values[p],dtype='<f2') for p in paths])

    def text(self, table, key):
        blob, = self.db.execute(f'SELECT vec FROM {table} WHERE id=?',(key,)).fetchone()
        return torch.from_numpy(np.frombuffer(blob,dtype='<f2').astype(np.float32))

    def vectors(self, p):
        pieces, caps = [], []
        start = 0
        for slot,e in enumerate(p.row['evidence']):
            n = p.slots.count(slot)
            pieces.append(self.clip(tuple(p.paths[start:start+n])))
            if self.caption:
                caps.append(self.text('captions',e['clip_id']).expand(n,-1))
            start += n
        return (torch.from_numpy(np.concatenate(pieces)).float(),self.text(self.question_table,p.uid),
                torch.cat(caps) if caps else None)


def inputs(provider,p,device):
    images,question,caption = provider.vectors(p)
    def norm(x):
        return F.normalize(x.to(device),dim=-1)
    meta = torch.tensor([p.seconds,p.slots,p.positions,p.ranks],device=device)
    return dict(images=norm(images),question=norm(question),meta=meta,
                caption=norm(caption) if caption is not None else None)
