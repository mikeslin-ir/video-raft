import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path('/data1/ccchu/video-raft/encoder_check_20261126')
CG = Path('/data1/ccchu/dataset/CG-Bench')
SPLIT = CG / 'splits/cg_split_20261126'
FRAMES = CG / 'merit-data/frames'
OLD = HERE.parent / 'clue_bound_20261125'
PYTHON = '/home/ccchu/miniconda3/envs/video-raft/bin/python'
HUB = Path('/data1/ccchu/hf-cache/hub')
MODELS = {
    'clip': HUB / 'models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41',
    'siglip': HUB / 'models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3',
}
LIMIT = {'clip': 77, 'siglip': 64}
VARIANTS = ('question', 'question_options')
POOLS = ('P-gold', 'P-top8')
COMMAND = f'{PYTHON} -B outputs/{HERE.name}/launch.py --stage all --launch'


def environment():
    sys.dont_write_bytecode = True
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    for name in ('HF_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TORCH_HOME', 'TMPDIR'):
        path = DATA / 'runtime' / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = os.environ['TMPDIR']


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def indexed(path):
    result = {}
    for row in rows(path):
        if row['uid'] in result:
            raise ValueError(f'Duplicate UID in {path}: {row["uid"]}')
        result[row['uid']] = row
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def atomic_path(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


@contextlib.contextmanager
def lock(key):
    with (HERE / ('.' + key + '.lock')).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'{key} already running') from exc
        yield
