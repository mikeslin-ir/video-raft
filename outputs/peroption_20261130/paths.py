import hashlib
import json
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path('/data1/ccchu/video-raft')
ART = ROOT / CODE.name
E2 = ROOT / 'e2_simple_20261129'
D4 = ROOT / 'd4_pilot_20261129'
FEATURES = ROOT / 'clip_selector_20261128'
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
ANCHOR = tuple(range(8))

def read(path):
    with path.open() as f:
        return json.load(f)

def write(name, obj):
    path = ART / name
    with path.with_suffix('.tmp').open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    path.with_suffix('.tmp').replace(path)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
