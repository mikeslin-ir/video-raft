"""Frozen study inputs and shared CPU/GPU encoding path."""
import hashlib
import json
import os
import stat
import time
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ['TZ'] = 'Asia/Taipei'
time.tzset()


def private_tmpdir(path):
    # vLLM appends "/" and a 36-character UUID to tempfile.gettempdir().
    length = len(os.fsencode(path)) + 1 + 36
    if length >= 100:
        raise ValueError(f'{path}: vLLM IPC path would be {length} bytes; must be under 100')
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise PermissionError(f'Unsafe TMPDIR {path}: expected an owned directory without group/world write access')
    if stat.S_IMODE(info.st_mode) != 0o700:
        path.chmod(0o700)
    return str(path)


# All real files live in this study. Workers run with cwd=HERE. The procfs
# spelling keeps vLLM's Unix socket address below the Linux length limit.
runtime = HERE / '.runtime'
runtime.mkdir(exist_ok=True)
tmp = HERE / '.ipc'
private_tmpdir_path = Path('/proc/self/cwd/.ipc')
if Path.cwd().resolve() == HERE:
    os.environ['TMPDIR'] = private_tmpdir(private_tmpdir_path)
else:
    tmp.mkdir(mode=0o700, exist_ok=True)
    os.environ['TMPDIR'] = str(tmp)
tempfile.tempdir = os.environ['TMPDIR']
os.environ['VLLM_RPC_BASE_PATH'] = os.environ['TMPDIR']
os.environ['CUDA_CACHE_PATH'] = str(runtime / 'cuda')
os.environ['FLASHINFER_WORKSPACE_BASE'] = str(runtime / 'flashinfer')
os.environ['TORCH_HOME'] = str(runtime / 'torch')
os.environ['XDG_CONFIG_HOME'] = str(runtime / 'config')
os.environ['NUMBA_CACHE_DIR'] = str(runtime / 'numba')
os.environ['WANDB_DISABLED'] = 'true'
for key in ('XDG_CACHE_HOME', 'MPLCONFIGDIR'):
    local = HERE / '.runtime' / key.lower()
    local.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(local)
for key in ('VLLM_CONFIG_ROOT', 'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR'):
    os.environ[key] = str(HERE / '.runtime' / key.lower())
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  VLLM_NO_USAGE_STATS='1')
os.environ.setdefault('HF_HOME', str(Path.home() / '.cache/huggingface'))
from utils.data import load_examples
from utils.frame_vllm_inference import build_frame_prompt, prepare_vision_inputs


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f:
            temp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            result.update(block)
    return result.hexdigest()


SOURCE = HERE.parent / 'solver_inputs_20261121'
META = ROOT / 'VTS/metadata'
ORIGINAL = read(ROOT/'VTS/outputs/checkpoints/rag_sft/training_config.json')
TEMPLATE = read(SOURCE/'configs/V0/D1.json')
TRAIN_PY = '/home/ccchu/miniconda3/envs/video-raft/bin/python'
STAGE_A = ('VG', 'D3', 'D1', 'D4-CG', 'D2')
PERMUTED = STAGE_A[:4]
EXTRAS = ('TG', 'TR', 'D4-LV')
VALID = ('VG', 'D3')
TEST = ('D1', 'D4-CG', 'D2', 'D4-LV')
ADAPTERS = ('B0', 'B1', 'B2', 'B3')


def catalog():
    return read(HERE/'inputs/catalog.json')


def config(v, d):
    info = catalog()[d]
    blind = v.endswith('-NE') or v == 'reference'
    c = dict(TEMPLATE)
    c.update(info, variant=v, dataset=d, no_evidence=blind, collect_no_evidence=False,
             supplement_ne_from=None, limit_mm_per_prompt={'image': 0 if blind else 48, 'video': 0})
    if v.startswith('B') and v != 'baseline':
        c['adapter'] = str(HERE/'checkpoints'/v.split('-')[0]/'adapter')
    if v.startswith('train-'):
        if '-smoke-' in v:
            c['smoke_steps'] = int(v.split('-')[3])
        c['worker_python'] = TRAIN_PY
        c['adapter'] = None
    if d == 'D3' and v in ADAPTERS:
        c['collect_no_evidence'] = True
    if d == 'D4-LV' and v in ADAPTERS:
        c['supplement_ne_from'] = 'D2'
    return c


def dataset(d):
    c = catalog()[d]
    if digest(c['data']) != c['input_sha256']:
        raise ValueError(f'{d}: manifest checksum mismatch')
    rows = load_examples(c['data'])
    if len(rows) != c['rows']:
        raise ValueError(f'{d}: manifest count mismatch')
    return rows


def build(row, c):
    stats = dict(covered_clips=0, capped_clips=0)
    if c.get('no_evidence'):
        row = dict(row, evidence=[], gold_evidence_ids=None, retriever='simple')
    messages, order = build_frame_prompt(row, SimpleNamespace(**c))
    return messages, order, stats


def load_processor(c):
    from transformers import AutoProcessor
    p = AutoProcessor.from_pretrained(c['adapter'] or c['model'], local_files_only=True)
    p.tokenizer.padding_side = 'left'
    if p.tokenizer.pad_token_id is None:
        p.tokenizer.pad_token = p.tokenizer.eos_token
    return p


def render(p, messages):
    return p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(p, messages):
    return p(text=[render(p, messages)], **prepare_vision_inputs([messages]),
             do_resize=False, padding=True, truncation=False, return_tensors='pt')


def cpu_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU preparation requires CUDA_VISIBLE_DEVICES=""')


def request_for(processor, messages):
    request = dict(prompt=render(processor, messages))
    images = prepare_vision_inputs([messages])['images']
    if images:
        request['multi_modal_data'] = {'image': images}
    return request



def control_uids(c, rows):
    if c['collect_no_evidence']:
        return {r['uid'] for r in rows}
    if c['supplement_ne_from']:
        covered = {r['uid'] for r in dataset(c['supplement_ne_from'])}
        return {r['uid'] for r in rows} - covered
    return set()

def reference_folder():
    # A previously started dedicated cache keeps priority over later Stage A runs.
    for variant in ('reference', 'scores'):
        folder = HERE/'runs'/variant/'TR'
        status = folder/'status.json'
        if status.exists() and read(status)['state']=='complete':
            return folder
    raise FileNotFoundError('Complete Stage A TR or run the text-only reference job')
