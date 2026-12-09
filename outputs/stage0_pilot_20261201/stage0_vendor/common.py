from pathlib import Path
from types import SimpleNamespace
import hashlib, json, os, tempfile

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


def build(row,c):
    from stage0_vendor.utils.frame_inference import build_frame_prompt
    if c.get('no_evidence'):
        row = dict(row,evidence=[],gold_evidence_ids=None,retriever='simple')
    msg, order = build_frame_prompt(row,SimpleNamespace(**c))
    return msg, order, dict(covered_clips=0,capped_clips=0)


def render(proc,msg):
    return proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)


def request_for(proc,msg):
    from stage0_vendor.utils.frame_vllm_inference import prepare_vision_inputs
    req = dict(prompt=render(proc,msg))
    images = prepare_vision_inputs([msg])['images']
    if images:
        req['multi_modal_data'] = {'image':images}
    return req


def cpu_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Set CUDA_VISIBLE_DEVICES="" for the controller and CPU preparation')
