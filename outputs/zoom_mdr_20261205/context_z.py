"""Shared study paths. Legacy modules are imported read-only."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ART = Path('/data1/ccchu/video-raft') / HERE.name
(ART/'runtime/tmp').mkdir(parents=True,exist_ok=True)
os.environ['TMPDIR'] = str(ART/'runtime/tmp')
sys.dont_write_bytecode = True
os.environ.update(PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  HF_HUB_OFFLINE='1', MPLCONFIGDIR=str(ART/'runtime/mpl'),
                  TORCHINDUCTOR_CACHE_DIR=str(ART/'runtime/inductor'),
                  TRITON_CACHE_DIR=str(ART/'runtime/triton'))
sys.path[:0] = [str(OUT/'grpo_v5_20261204'), str(OUT/'s7_final_20261204')]
from s7 import check, key, read, sha, commit

RULES = read(HERE/'decision-rule.json')

def signed(path, payload):
    return commit(path, dict(payload=payload, sha256=key(payload)))['payload']

def verified(path):
    record = read(path)
    check(key(record['payload']) == record['sha256'], 'Invalid receipt '+str(path))
    return record['payload']

def module_file(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
