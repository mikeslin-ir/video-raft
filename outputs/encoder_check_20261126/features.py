"""Frozen encoders and a resumable path-keyed float16 feature store."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from PIL import Image

from common import LIMIT, MODELS, VARIANTS, digest, lock, read


def processor(name):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MODELS[name], local_files_only=True, use_fast=False)


def lengths(proc, texts):
    ids = proc.tokenizer(texts, truncation=False, padding=False, verbose=False)['input_ids']
    return [len(seq) for seq in ids]


class Frozen:
    def __init__(self, name, device):
        import torch
        from transformers import CLIPModel, SiglipModel
        self.proc = processor(name)
        self.name = name
        self.device = device
        self.dtype = torch.float16 if device == 'cuda:0' else torch.float32
        cls = CLIPModel if name == 'clip' else SiglipModel
        self.model = cls.from_pretrained(MODELS[name], local_files_only=True, dtype=self.dtype)
        self.model.to(device).eval().requires_grad_(False)

    def images(self, paths):
        import torch
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert('RGB'))
        pixels = self.proc(images=images, return_tensors='pt')['pixel_values']
        with torch.inference_mode():
            values = self.model.get_image_features(pixel_values=pixels.to(self.device, self.dtype))
        return values.float().cpu().numpy()

    def texts(self, texts):
        import torch
        n = lengths(self.proc, texts)
        tokens = self.proc(text=texts, padding='max_length', max_length=LIMIT[self.name],
                           truncation=True, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            values = self.model.get_text_features(**tokens)
        return values.float().cpu().numpy(), n


class Fake:
    """Deterministic pixel- and text-dependent embeddings for CPU acceptance."""
    def __init__(self, name):
        self.name = name
        self.proc = processor(name)

    def images(self, paths):
        vectors = []
        for p in paths:
            with Image.open(p) as im:
                vectors.append(np.asarray(im.convert('RGB').resize((2, 2))).flatten() + 1.)
        return np.stack(vectors)

    def texts(self, texts):
        def vector(text):
            key = (self.name + text).encode()
            return np.frombuffer(hashlib.sha256(key).digest()[:12], np.uint8) + 1.
        return np.stack([vector(t) for t in texts]), lengths(self.proc, texts)


def normalized(values):
    x = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('Invalid encoder output')
    return np.asarray(x / norms, dtype='<f2')


def batches(seq, size):
    for start in range(0, len(seq), size):
        yield seq[start:start + size]


def extract(root, name, make_encoder, fake=False):
    manifest = root / 'val.json'
    data = read(manifest)
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / (name + '.sqlite')
    signature = json.dumps([digest(manifest), str(MODELS[name]), fake, 'normalized-f16-v1'])
    with lock(('fake-' if fake else '') + name), sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata(k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS images(path TEXT PRIMARY KEY, feature BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS texts(uid TEXT, variant TEXT, tokens INTEGER, feature BLOB NOT NULL,
                                             PRIMARY KEY(uid,variant));
        """)
        meta = dict(db.execute('SELECT k,v FROM metadata'))
        if meta and meta['signature'] != signature:
            raise ValueError(f'Incompatible feature cache {db_path}')
        if 'complete' in meta:
            print(name, 'using completed feature cache', flush=True)
            return
        with db:
            db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('signature', signature))
        present = {p for p, in db.execute('SELECT path FROM images')}
        missing = [p for p in data['paths'] if p not in present]
        encoder = make_encoder(name)
        elapsed = float(meta.get('image_seconds', '0'))
        for batch_i, paths in enumerate(batches(missing, 32 if name == 'clip' else 12)):
            started = time.monotonic()
            features = normalized(encoder.images(paths))
            if len(features) != len(paths):
                raise ValueError('Image count mismatch')
            with db:
                db.executemany('INSERT INTO images VALUES (?,?)',
                               [(p, v.tobytes()) for p,v in zip(paths, features)])
                elapsed += time.monotonic() - started
                db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('image_seconds', str(elapsed)))
            if batch_i % 100 == 0 and not fake:
                print(name, 'through', paths[-1], flush=True)
        for variant_i, variant in enumerate(VARIANTS):
            for batch in batches(data['questions'], 32):
                vectors, lens = encoder.texts([q['texts'][variant_i] for q in batch])
                features = normalized(vectors)
                if len(features) != len(batch) or len(lens) != len(batch):
                    raise ValueError('Text count mismatch')
                with db:
                    db.executemany('INSERT OR REPLACE INTO texts VALUES (?,?,?,?)',
                                   [(q['uid'], variant, n, v.tobytes())
                                    for q,n,v in zip(batch, lens, features)])
        costs = dict(frames_encoded=len(data['paths']), image_seconds=elapsed,
                     images_per_second=len(data['paths']) / elapsed,
                     truncated={v: db.execute('SELECT count(*) FROM texts WHERE variant=? AND tokens>?',
                                              (v, LIMIT[name])).fetchone()[0] for v in VARIANTS})
        with db:
            db.execute('INSERT INTO metadata VALUES (?,?)', ('complete', json.dumps(costs)))
        print(name, costs, flush=True)


def load_features(root, name, data):
    path = root / (name + '.sqlite')
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        meta = dict(db.execute('SELECT k,v FROM metadata'))
        if json.loads(meta['signature'])[0] != digest(root / 'val.json') or 'complete' not in meta:
            raise ValueError(f'Incomplete or incompatible store {path}')
        keys = {p:i for i,p in enumerate(data['paths'])}
        matrix = None
        for p, blob in db.execute('SELECT path,feature FROM images'):
            v = np.frombuffer(blob, dtype='<f2')
            if matrix is None:
                matrix = np.empty((len(keys), len(v)), dtype=np.float16)
            matrix[keys.pop(p)] = v
        if keys:
            raise ValueError(f'Missing image features in {path}')
        texts = {(uid,v):np.frombuffer(b, dtype='<f2') for uid,v,b in
                 db.execute('SELECT uid,variant,feature FROM texts')}
        costs = dict(json.loads(meta['complete']), feature_store_bytes=path.stat().st_size,
                     image_vector_bytes=matrix.nbytes)
        return matrix, texts, costs
