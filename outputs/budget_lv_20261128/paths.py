"""Study paths, isolated caches and atomic publication."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from integrity_check import ART, CODE, ROOT, SPLIT, sha

sys.dont_write_bytecode = True
sys.path.append(str(ROOT))
NB = CODE.parent/'baseline_newsplit_20261126'
E_DIR = ART.parent/'clip_selector_20261128/runs/E1-C-f1-const-9a8b2e35f7d569dd'
F_DIR = ART.parent/'frame_selector_20261127'
F_ID = 'f1-133bf1b293f108a9'
LV = CODE.parent/'lvbench/simple_frames'
META = ROOT/'VTS/metadata'
D4 = META/'inputs/lvbench_rag.jsonl'
D2 = META/'inputs/lvbench_oracle.jsonl'
ARCH = META/'oracle_distractors_s42'
CPU = '/home/ccchu/miniconda3/envs/video-raft/bin/python'
VLLM = '/data2/ccchu/envs/vts-vllm-bench/bin/python'

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open() as f:
        yield from map(json.loads, f)

def indexed(p):
    out = {}
    for r in rows(p):
        uid = r['uid']
        if uid in out:
            raise ValueError(f'Duplicate {uid} in {p}')
        out[uid] = r
    return out

def output(p):
    p = Path(subprocess.check_output(['readlink','-f',p], text=True).strip())
    if not p.is_relative_to(ART):
        raise ValueError(f'Output escaped study: {p}')
    print('readlink -f', p, flush=True)
    return p

@contextmanager
def atomic(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    dest = output(p)
    fd, path = tempfile.mkstemp(dir=dest.parent)
    os.close(fd)
    temp = Path(path)
    try:
        yield temp
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)

def save(p, obj):
    with atomic(p) as temp:
        temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def runtime(cpu=True, cache_root=ART/'runtime'):
    if cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4', OMP_NUM_THREADS='4',
                      TOKENIZERS_PARALLELISM='false', VLLM_NO_USAGE_STATS='1',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    for k in ('TMPDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','VLLM_CACHE_ROOT','VLLM_CONFIG_ROOT',
              'CUDA_CACHE_PATH','HF_HOME','HF_HUB_CACHE','TORCH_HOME','MPLCONFIGDIR',
              'TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','NUMBA_CACHE_DIR'):
        p = cache_root/k.lower()
        p.mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(output(p))
    os.environ['VLLM_RPC_BASE_PATH'] = os.environ['TMPDIR']
    tempfile.tempdir = os.environ['TMPDIR']

sys.path.insert(1,str(CODE/'vendor'))
