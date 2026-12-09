"""Selector-B video layout and archive checks shared by workers and the label-free probe."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
import os
import sqlite3
import sys

from v5_common import ROOT, atomic, check, key, s7, sha, signed, v4, verified
import numpy as np
import torch
import regions
from inventory import paths

B_SOURCE = 'd3b62ac036a14e5978f44553656b98aaf35b08a644af3716b8d7c297a487fb8b'
REFERENCE = '7850dfb52f11820397c6511016153304f91c8225cec0aacd2ef86088c99a960f'


def video_jobs(clips):
    jobs = []
    for video, ids in sorted(regions.partition(clips).items()):
        entries = []
        for cid in ids:
            c = clips[cid]
            names = c['frame_files']
            check(cid == c['clip_id'] and names and paths(dict(c, count=len(names))) == names,
                  'Native frame identity/order differs for '+cid)
            entries.append([cid, names])
        jobs.append([video, entries])
    return jobs


def shard_path(video, stage):
    return ROOT/stage/'regions/b-video-v1'/(key(video)+'.npy')


def complete(job, stage):
    video, entries = job
    path = shard_path(video, stage)
    receipt = path.with_suffix('.json')
    if not receipt.exists():
        return False
    r = verified(receipt)
    check(r['layout'] == key(entries) and r['video'] == video and r['source'] == B_SOURCE
          and r['sha256'] == sha(path), 'Region video binding changed '+video)
    return True


def b_functions(proc, model, pool):
    # B registered the source bytes and defined decode/encode inside extract().
    # Load just those two definitions from that pinned file so both studies execute
    # the same function bodies without editing the registered B implementation.
    from PIL import Image
    path = Path(regions.__file__)
    check(path == v4.BCODE/'regions.py' and sha(path) == B_SOURCE, 'Selector-B encoder source changed')
    tree = ast.parse(path.read_bytes(), filename=str(path))
    extract = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'extract')
    helpers = [n for n in extract.body if isinstance(n, ast.FunctionDef)]
    check([n.name for n in helpers] == ['decode','encode'], 'Unexpected B encoder')
    env = dict(Image=Image, proc=proc, pool=pool, model=model, torch=torch, frame_tokens=regions.frame_tokens)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(path), 'exec'), env)
    return env['encode']


@contextmanager
def b_encoder(card):
    from transformers import AutoProcessor, SiglipModel
    check(Path(sys.executable).samefile('/home/ccchu/miniconda3/envs/video-raft/bin/python'),
          'Selector-B features require the video-raft interpreter')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    proc = AutoProcessor.from_pretrained(v4.old.SIGMODEL, use_fast=False, local_files_only=True).image_processor
    model = SiglipModel.from_pretrained(v4.old.SIGMODEL, dtype=torch.float16, local_files_only=True).to('cuda:0').eval()
    with ThreadPoolExecutor(8) as pool:
        encode = b_functions(proc, model, pool)
        sample_card = 2 + card % 2
        ref = v4.B/'reference-globals.npz'
        check(sha(ref) == REFERENCE, 'B reference changed')
        with np.load(ref) as a:
            actual = encode(a[f'paths{sample_card}'].tolist())[::16,0]
            expected = a[f'globals{sample_card}']
        error = float(np.abs(actual.astype('f')-expected.astype('f')).max())
        print(f'B reference card={sample_card} exact={np.array_equal(actual, expected)} max_abs={error:g}', flush=True)
        check(np.array_equal(actual, expected), 'Exact selector-B reference parity failed')
        yield encode


def archive_db(stage):
    check(stage in ('sealed','test'), 'Invalid region stage')
    split = 'test' if stage == 'test' else 'val'
    path = s7.BASE/f'frame_selector_20261127/siglip/features/{split}.sqlite'
    return closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True))


def encode_video(job, encode, db, stage):
    video, entries = job
    names = [p for _, frames in entries for p in frames]
    check(names and len(set(names)) == len(names), 'Duplicate/empty video frame inventory '+video)
    stats = dict(frames=len(names), exact=0, max_abs=0., max_rel=0., max_l2=0.)
    values = []
    for start in range(0, len(names), 128):
        batch = names[start:start+128]
        tokens = encode(batch)
        check(tokens.shape == (len(batch),5,1152) and tokens.dtype == np.dtype('<f2')
              and np.isfinite(tokens).all(), 'Invalid region representation '+video)
        placeholders = ','.join('?' for _ in batch)
        blobs = dict(db.execute(f'select id,vec from images where id in ({placeholders})', batch))
        check(blobs.keys() == set(batch), 'Missing archive frame '+str(set(batch)-blobs.keys()))
        ref = np.stack([np.frombuffer(blobs[p], '<f2') for p in batch]).astype('f')
        diff = np.abs(tokens[:,0].astype('f')-ref)
        check(np.isfinite(diff).all(), 'Non-finite archive difference '+video)
        abs_error = diff.max(1)
        l2 = np.linalg.norm(diff, axis=1)
        stats['exact'] += int((abs_error == 0).sum())
        stats['max_abs'] = max(stats['max_abs'], float(abs_error.max()))
        stats['max_rel'] = max(stats['max_rel'], float((diff/np.maximum(np.abs(ref), np.finfo('e').tiny)).max()))
        stats['max_l2'] = max(stats['max_l2'], float(l2.max()))
        # Twice the measured open envelope, rounded up. Test uses the tighter
        # native-archive envelope (no legacy validation vectors were imported).
        atol, l2tol = (.016,.16) if stage == 'sealed' else (.004,.04)
        bad = np.flatnonzero((abs_error > atol) | (l2 > l2tol))
        if len(bad):
            raise ValueError(f'{stage} {video} archive parity failed {batch[bad[0]]} {stats} limits={atol},{l2tol}')
        values.append(tokens)
    print(f'{stage} {video} archive parity {stats}', flush=True)
    return np.concatenate(values), stats


@contextmanager
def region_encoder(stage, card):
    with b_encoder(card) as encode, archive_db(stage) as db:
        def process(job):
            if complete(job, stage):
                return
            video, entries = job
            values, stats = encode_video(job, encode, db, stage)
            path = shard_path(video, stage)
            atomic(path, lambda f: np.save(f, values, allow_pickle=False))
            signed(path.with_suffix('.json'), dict(video=video, layout=key(entries), source=B_SOURCE,
                                                  sha256=sha(path), parity=stats))
        yield process
