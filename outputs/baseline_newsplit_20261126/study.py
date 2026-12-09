"""Study paths and the local bindings consumed by the archived workers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent/'solver_retrain_20261122'
BOUND = HERE.parent/'clue_bound_20261125'
GATE = HERE.parent/'selector32_20261125'
SOURCE = HERE.parent/'solver_inputs_20261121'
META = ROOT/'VTS/metadata'
SRC = HERE.parent/'cgbench/simple_frames'
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
INPUT = SPLIT/'inputs'
TRAIN_PY = '/home/ccchu/miniconda3/envs/video-raft/bin/python'
VLLM_PY = '/data2/ccchu/envs/vts-vllm-bench/bin/python'
sys.path.extend(map(str,(ROOT,PARENT,BOUND,GATE)))
VIEWS = {'test': ('blind','top8','gold-V0','gold-clue48'), 'val': ('top8','gold-clue48')}
MODELS = ('base','nb-s42','nb-s43')
COUNTS = dict(train=3229,val=461,test=922)
PERMUTED = ()

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with Path(p).open() as f:
        yield from map(json.loads,f)

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()

def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,path)

def save(path, value):
    atomic(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def serialize(r):
    return json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'

def cpu_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Set CUDA_VISIBLE_DEVICES="" for the controller and CPU preparation')

def now():
    return datetime.now(timezone.utc).isoformat()

def split_rows():
    # Resolve the atomic split publication once across all three files.
    base = (SPLIT/'.current').resolve(strict=True)
    result = {s:list(rows(base/f'{s}.jsonl')) for s in COUNTS}
    seen, videos = set(), set()
    for s, group in result.items():
        uids = {r['uid'] for r in group}
        vids = {r['video_id'] for r in group}
        if (len(uids)!=len(group) or len(group)!=COUNTS[s] or seen & uids or videos & vids
                or any(r['split']!=s for r in group)):
            raise ValueError(f'Invalid frozen {s} split')
        seen.update(uids)
        videos.update(vids)
    if len(videos)!=1186:
        raise ValueError('Unexpected frozen video count')
    return result

def split_hash(group):
    return hashlib.sha256(''.join(serialize({k:v for k,v in r.items() if k!='s5_label'})
                                  for r in group).encode()).hexdigest()

def view_path(split,view):
    return INPUT/f'{split}-{view}.jsonl'

def dataset(d):
    from utils.data import load_examples
    split = {'TR':'train','D3':'val'}[d]
    return load_examples(view_path(split,'top8'))

def reference_folder():
    raise ValueError('B1 uses no reference model')

ORIGINAL = read(PARENT/'checkpoints/B1/training_config.json')

def build(row,c):
    from utils.frame_inference import build_frame_prompt
    if c.get('no_evidence'):
        row = dict(row,evidence=[],gold_evidence_ids=None,retriever='simple')
    msg, order = build_frame_prompt(row,SimpleNamespace(**c))
    return msg, order, dict(covered_clips=0,capped_clips=0)

def render(proc,msg):
    return proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)

def request_for(proc,msg):
    from utils.frame_vllm_inference import prepare_vision_inputs
    req = dict(prompt=render(proc,msg))
    images = prepare_vision_inputs([msg])['images']
    if images:
        req['multi_modal_data'] = {'image':images}
    return req

def control_uids(c,group):
    return set()
