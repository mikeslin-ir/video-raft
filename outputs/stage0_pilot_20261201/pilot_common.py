import hashlib
import json
from pathlib import Path
from pilot_integrity import ART, CODE, SPLIT, digest
from stage0_vendor.common import read, save

CPU = Path('/home/ccchu/miniconda3/envs/video-raft/bin/python')
VLLM = Path('/data2/ccchu/envs/vts-vllm-bench/bin/python')
MODEL = Path('/data1/ccchu/models/Qwen3-VL-32B-Instruct')
DATA = SPLIT / 'inputs/val-top8.jsonl'
NB = CODE.parent / 'baseline_newsplit_20261126'
CFG = NB / 'runs/val/nb-s42/top8/run_config.json'
E2 = ART.parent / 'e2_simple_20261129'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows():
    cfg = read(CFG)
    require(Path(cfg['data']) == DATA and digest(DATA) == cfg['input_sha256'], 'Val input changed')
    with DATA.open() as f:
        rows = {r['uid']: r for r in map(json.loads, f)}
    require(len(rows) == 461, 'Expected 461 unique validation UIDs')
    return rows


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def signature(req):
    # Include the ordered pixel payload and its interpretation, as well as UTF-8 chat.
    images = req['multi_modal_data']['image']
    return dict(prompt=sha_bytes(req['prompt'].encode()), images=[
        [im.mode, *im.size, sha_bytes(im.tobytes())] for im in images])


def object_hash(obj):
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode())
