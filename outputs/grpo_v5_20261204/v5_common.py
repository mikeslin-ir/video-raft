"""Shared paths, pinned train population, atomic artifacts and deterministic seeds."""
import json
import os
import sys
import tempfile
from contextvars import ContextVar
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
for directory in ('s7_final_20261204', 'selector_v4_20261204'):
    sys.path.append(str(HERE.parent / directory))
import s7
from s7 import check, sha, key, read, commit
import common_v4 as v4
# Bind B's selector before the S7 encoder scheduler adds its legacy import path.
from features_v4 import Engineered, FullBank
import torch

ROOT = s7.BASE / HERE.name
SMOKE_STAGE = 'smoke-fix2'
SPLIT_HASH = '9e9289f7fcc0ec1376457c81a229fe44ac9a7598d3d3c20960023f578aebfce5'
S7_HASH = '9dcff20eaeb0c793db8b8e76173f65d32f041fc1ebf82ca808d31f677ee4e30c'


@lru_cache(None)
def split():
    path = v4.ROOT / 'freeze.json'
    check(sha(path) == SPLIT_HASH, 'v4 freeze changed')
    packet = read(path)
    for filename in ('allocation.json', 'train.json'):
        path = v4.B / filename
        check(sha(path) == packet['pins'][str(path)], 'v4 population drift')
    rows = read(v4.B / 'train.json')
    groups = []
    for name, nq, nv in [('development', 2940, 747), ('holdout', 289, 83)]:
        group = packet[name]
        uids, videos = group['questions'], group['videos']
        check(len(set(uids)) == nq and len(set(videos)) == nv and
              sorted({rows[u]['video'] for u in uids}) == videos and
              v4.object_hash(uids) == group['question_sha256'] and
              v4.object_hash(videos) == group['video_sha256'], 'Split mismatch')
        groups.append(uids)
    check(set(groups[0]).isdisjoint(groups[1]) and set(groups[0]+groups[1]) == rows.keys() and
          sorted(read(v4.B/'allocation.json')['selection_videos']) == packet['holdout']['videos']
          and set(packet['development']['videos']).isdisjoint(packet['holdout']['videos']), 'Split overlap')
    return (*groups, rows)


def seed(*parts):
    return int(key([42, *parts])[:15], 16)


def shuffled(items, *parts):
    return sorted(items, key=lambda u: seed(*parts, u))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def replace_json(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, allow_nan=False, indent=2).encode()))


def signed(path, obj):
    return commit(path, dict(payload=obj, sha256=key(obj)))['payload']


def verified(path):
    obj = read(path)
    check(key(obj['payload']) == obj['sha256'], 'Invalid checksum '+str(path))
    return obj['payload']


@lru_cache(None)
def s7_freeze():
    path = s7.ART/'freeze.json'
    check(sha(path) == S7_HASH, 'S7 parent changed')
    return read(path)


def pinned_s7(name, stage='test'):
    path = s7.ART/stage/name
    check(sha(path) == s7_freeze()['files'][str(path)], 'S7 test plan drift')
    return read(path)


@lru_cache(None)
def train_features():
    eng = Engineered('train')
    fit = json.loads(json.dumps(eng.fit(split()[0]), allow_nan=False))
    check(fit['a'] > 0, 'Invalid calibration')
    return eng, fit


@lru_cache(1)
def full_bank():
    packet = read(v4.ROOT/'freeze.json')
    for path in (v4.TRAIN, v4.EVIDENCE/'evidence-train.npz', v4.B/'regions/complete.json',
                 v4.B/'catalog.json', v4.B/'query-index.json', v4.B/'queries.npz'):
        check(sha(path) == packet['pins'][str(path)], 'Feature input changed '+str(path))
    return FullBank('train')


@torch.inference_mode(False)
@torch.no_grad()
def features(u, eng=None):
    if eng is None:
        eng, _ = train_features()
    f = full_bank().full(u, 'v5', 'cpu', eng)
    f['s1'] = torch.from_numpy(eng.scores[eng.index[u], f['rank'].numpy()])
    f['scale'] = eng.a
    return f


def rotations(u, epoch, n):
    offset = seed('rotation', epoch, u) % n
    return [offset, (offset+n//2) % n]


_validating = ContextVar('v5_validation', default=False)


@contextmanager
def validation_access():
    token = _validating.set(True)
    try:
        yield
    finally:
        _validating.reset(token)


def install_boundary():
    """Reject protected split artifacts, and gate CG test features/labels at file access."""
    from urllib.parse import unquote
    protected_parts = {'open','sealed','open.json','val.json','val.jsonl','val-top8.jsonl',
                       'val-top32.jsonl','evidence-val.npz','features-val.pt','val.sqlite'}
    allowed_test = False

    def guard(event, args):
        nonlocal allowed_test
        if event not in ('open','sqlite3.connect'):
            return
        name = args[0]
        if not isinstance(name, (str,bytes,os.PathLike)):
            return
        raw = os.fsdecode(name)
        if raw.startswith('file:'):
            raw = unquote(raw[5:].split('?')[0])
        # Only the study, dataset and experiment roots contain split data.
        if not raw.startswith(('/data1/ccchu/', str(HERE.parents[1]))):
            return
        path = Path(raw)
        if not _validating.get() and (protected_parts.intersection(path.parts) or path.name.startswith(('open-', 'sealed-'))):
            raise PermissionError('Protected split '+str(path))
        if (path in (s7.CG/'test.jsonl', s7.CG/'inputs/test-top32.jsonl') or
            path.name in ('features-test.pt','evidence-test.npz','test.sqlite') or
            path.is_relative_to(s7.ART/'test/scores') or path == s7.ART/'test/manifest.json'):
            if not allowed_test:
                from evaluation_v5 import decision
                decision()
                allowed_test=True
    sys.addaudithook(guard)
    return guard
