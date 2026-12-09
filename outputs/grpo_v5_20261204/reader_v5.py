"""Mixed production requests, archive proofs, checksummed cache and S7 scheduling."""
from functools import lru_cache
from time import monotonic
from concurrent.futures import ThreadPoolExecutor

from v5_common import (HERE, ROOT, check, key, read, s7, s7_freeze, sha,
                       signed, split, v4, verified)
from reader_plan import train_plan
import density
from prepare import processor, fingerprint_image
from stage0_vendor import common
from stage0_vendor.options import label_ids
from stage0_vendor.rotation import shifted
from stage0_vendor.utils.prompting import simple_question_header
from hf import fingerprint
from pilot_common import sha_bytes
from s7_state import score as s7_score
import numpy as np
import records

processor = lru_cache(1)(processor)


@lru_cache(1)
def reader_id():
    pins = s7_freeze()['solver']
    check(str(v4.CFG) in pins and sha(v4.CFG) == pins[str(v4.CFG)], 'Reader config drift')
    return key(pins)


@lru_cache(1)
def verify_solver():
    from pathlib import Path
    for path, digest in s7_freeze()['solver'].items():
        check(sha(Path(path)) == digest, 'Reader bytes changed '+path)
    return reader_id()


def prompt(proc, row, k):
    row = dict(row, answer=min(row['options']))
    msg = common.build(row, read(v4.CFG))[0]
    msg[-1]['content'][0]['text'] = simple_question_header(shifted(row, k))
    return common.render(proc, msg)+'Answer:'


def make_requests(plan, rotations):
    proc = processor()
    grids = {}
    rows = {}
    tasks = set()
    for u, q in plan['questions'].items():
        for arm, view in q['views'].items():
            row = rows[u, arm] = density.evidence(plan, u, arm)
            grids[u, arm] = density.path_grids(row, view)
            tasks.update(grids[u, arm])
    tasks = sorted(tasks)
    signatures = {}
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(tasks), 256):
            batch = tasks[i:i+256]
            signatures.update(zip(batch, pool.map(fingerprint_image, batch)))
    result = {}
    for u, q in plan['questions'].items():
        result[u] = {}
        ids = label_ids(proc.tokenizer, sorted(q['row']['options']))
        for arm, view in q['views'].items():
            cells = result[u][arm] = {}
            images = [signatures[t] for t in grids[u, arm]]
            for k in rotations[u]:
                text = prompt(proc, rows[u, arm], k)
                h = key(dict(prompt=sha_bytes(text.encode()), images=images, label_ids=ids))
                cells[str(k)] = dict(hash=h, tokens=len(proc.tokenizer(text).input_ids)+view['visual_tokens']-len(images))
    return result


def train_render(menus, held=False):
    allowed = split()[int(held)]
    check(menus.keys() <= set(allowed), 'Wrong reader population')
    return train_plan(menus)


def cache_key(cell, k):
    return key([reader_id(), cell, int(k)])


def receipt_path(cell, k):
    ident = cache_key(cell, k)
    return ROOT/'scores'/ident[:2]/(ident+'.json')


def scores_ok(values, n):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all():
        raise FloatingPointError('Non-finite reader receipt')
    check(a.shape == (n,) and abs(np.exp(a).sum()-1) < 1e-4, 'Invalid reader distribution')


def store_score(cell, k, displayed, source):
    scores_ok(displayed, len(displayed))
    signed(receipt_path(cell, k), dict(reader=reader_id(), cell=cell, shift=k, displayed=displayed, source=source))


def cached_receipt(cell, k, n):
    path = receipt_path(cell, k)
    if not path.exists():
        return None
    obj = verified(path)
    check((obj['reader'], obj['cell'], obj['shift']) == (reader_id(), cell, k), 'Stale cache receipt')
    scores_ok(obj['displayed'], n)
    return obj


def cached(cell, k, n):
    obj = cached_receipt(cell,k,n)
    return obj['displayed'] if obj is not None else None


@lru_cache(1)
def history():
    from history_v4 import source
    paths = [*v4.HISTORY, v4.B/'audit', v4.U/'mixed/audit', v4.ROOT/'v3/reader',
             v4.ROOT/'v4/reader', v4.ROOT/'v5/held/reader']
    by_request, by_action = {}, {}
    pins = read(v4.ROOT/'freeze.json')['pins']
    for run in paths:
        if not (run/'freeze.json').exists():
            continue
        path = run/'freeze.json'
        if str(path) in pins:
            check(sha(path)==pins[str(path)], 'Archive producer drift '+str(path))
        identity, plan, req = source(run)
        for u, arms in req.items():
            q = plan['questions'][u]
            for arm, cells in arms.items():
                view = q['views'][arm]
                for k, cell in cells.items():
                    if records.path(run, arm, u, int(k)).is_file():
                        by_request.setdefault((int(k), cell['hash']), (run, identity, u, arm, cell, view))
                        by_action.setdefault((u, tuple(view['clips']), int(k)), cell)
    return by_request, by_action


@lru_cache(1)
def open_receipts():
    from reader_plan import archives
    from history_v4 import source
    runs = [*archives(), *((run,*source(run)) for run in v4.OPEN_PRIOR if (run/'freeze.json').exists())]
    index = {}
    for run,identity,plan,req in runs:
        for u,arms in req.items():
            for arm,cells in arms.items():
                for k,c in cells.items():
                    if records.path(run,arm,u,int(k)).is_file():
                        index.setdefault((int(k),c['hash']), (run,identity,u,arm,c,plan['questions'][u]['views'][arm]))
    return index


@lru_cache(1)
def sealed_keys():
    from v5_common import pinned_s7
    req = pinned_s7('requests.json','sealed')
    return {(int(k),c['hash']) for arms in req.values() for cells in arms.values() for k,c in cells.items()}


def archive(cell, k, n, test=False, validation=None):
    if test:
        # S7 test plans have fixed production shifts. Check the actual shift binding.
        if (k, cell['hash']) not in s7_test_keys():
            return None
        ident = s7_reader_freeze()
        result = s7_score(s7.ART/'test', ident, cell, n)
        return None if result is None else (result, ['S7', ident, cell['hash']])
    if validation == 'sealed':
        if (k,cell['hash']) not in sealed_keys():
            return None
        ident = s7_reader_freeze()
        v = s7_score(s7.ART/'sealed',ident,cell,n)
        return None if v is None else (v,['S7 sealed',ident,cell['hash']])
    index = open_receipts() if validation=='open' else history()[0]
    ref = index.get((k, cell['hash']))
    if ref is None:
        return None
    run, identity, u, arm, old, view = ref
    r = records.load(run, identity, arm, u, k, n)
    check(old == cell and r['request_sha256'] == cell['hash'] and r['tokens'] == cell['tokens']
          and r['counts'] == view['counts'] and r['visual_tokens'] == view['visual_tokens'], 'Archive mismatch')
    displayed = [r['aligned'][(j+k)%n] for j in range(n)]
    return displayed, [str(records.path(run, arm, u, k)), v4.object_hash(r)]


@lru_cache(None)
def s7_reader_freeze():
    path = s7.ART/'freeze-fix2.json'
    ident = sha(path)
    check(ident == 'ee52ad46ba1c99f128ce79b2b500a568c8c40cac66b9a85d5d6b8ddbc01737d4', 'S7 freeze drift')
    return ident


@lru_cache(1)
def s7_test_keys():
    from v5_common import pinned_s7
    req = pinned_s7('requests.json')
    return {(int(k), c['hash']) for arms in req.values() for cells in arms.values() for k,c in cells.items()}


def hardware():
    # S7 looks up its globals at dispatch and in the child guard.
    import hardware as hw
    check(hw.__file__ == str(s7.CODE/'hardware.py'), 'Unexpected hardware implementation')
    hw.ART, hw.CODE = ROOT, HERE
    return hw


def schedule(plan, req, test=False, dry=False, validation=None):
    seen, jobs = set(), []
    for u, arms in req.items():
        n = len(plan['questions'][u]['row']['options'])
        for arm, cells in arms.items():
            for shift, cell in cells.items():
                k = int(shift)
                ident = cache_key(cell, k)
                if ident in seen:
                    continue
                seen.add(ident)
                if cached(cell, k, n) is not None:
                    continue
                hit = archive(cell, k, n, test, validation)
                if hit:
                    if not dry:
                        store_score(cell, k, *hit)
                else:
                    jobs.append([u, arm, k, cell['tokens']])
    return sorted(jobs, key=lambda x: -x[-1]), len(seen)


def acquire(stage, plan, shifts, cards, test=False, known=None, validation=None):
    run = ROOT/stage
    signed(run/'plan.json', plan)
    path = run/'requests.json'
    if path.exists():
        req = verified(path)
    else:
        req = make_requests(plan, shifts) if known is None else known
        signed(path, req)
    for u, arms in req.items():
        check(arms.keys() == plan['questions'][u]['views'].keys() and
              all(set(c)==set(map(str,shifts[u])) for c in arms.values()), 'Incomplete reader request plan')
    check(req.keys() == shifts.keys() == plan['questions'].keys(), 'Reader population mismatch')
    jobs, total = schedule(plan, req, test, validation=validation)
    # Record the original count. A retry can have fewer unfinished receipts.
    if not (run/'budget.json').exists():
        signed(run/'budget.json', dict(unique=total, new=len(jobs)))
    if jobs:
        verify_solver()
        hardware().launch_workers(stage, 'reader', length_batches(jobs), cards)
    result = {}
    completed, elapsed = set(), {}
    for u, arms in req.items():
        result[u] = {}
        for arm, cells in arms.items():
            values = []
            for k in shifts[u]:
                cell = cells[str(k)]
                receipt = cached_receipt(cell,k,len(plan['questions'][u]['row']['options']))
                check(receipt is not None, 'Missing reader receipt')
                values.append(receipt['displayed'])
                ident = cache_key(cell,k)
                completed.add(ident)
                src = receipt['source']
                if isinstance(src,dict) and src.get('stage')==stage:
                    elapsed[ident] = src['worker_seconds']
            result[u][arm] = values
    budget = verified(run/'budget.json')
    check(len(completed)==budget['unique']==total and len(elapsed)<=budget['new']<=total,
          'Incomplete reader census')
    signed(run/'reader-time.json',dict(completed=len(completed), new=len(elapsed),
                                       worker_seconds=sum(elapsed.values())))
    return result


def length_batches(jobs):
    """Queue similar token lengths together; retrying reconstructs from missing receipts."""
    groups = []
    for job in sorted(jobs,key=lambda j:-j[3]):
        if not groups or len(groups[-1])==2 or groups[-1][0][3]>1.125*job[3]:
            groups.append([])
        groups[-1].append(job)
    return groups


def collate(encoded, pad_id):
    import torch
    from torch.nn.functional import pad
    length = max(b['input_ids'].shape[1] for b in encoded)
    result = {}
    for name in encoded[0]:
        tensors = [b[name] for b in encoded]
        if name in ('input_ids','attention_mask','mm_token_type_ids','token_type_ids'):
            value = pad_id if name=='input_ids' else 0
            tensors = [pad(t,(length-t.shape[1],0),value=value) for t in tensors]
        else:
            check(name in ('pixel_values','image_grid_thw'), 'Unsupported reader batch field '+name)
        result[name] = torch.cat(tensors)
    return result


def processor_job(stage):
    from transformers import Qwen3VLForConditionalGeneration
    from peft import PeftModel
    import torch
    plan = verified(ROOT/stage/'plan.json')
    req = verified(ROOT/stage/'requests.json')
    cfg = read(v4.CFG)
    proc = processor()
    base = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'], torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'':'cuda:0'}, local_files_only=True)
    model = PeftModel.from_pretrained(base, cfg['adapter'], autocast_adapter_dtype=False).eval()

    @torch.inference_mode()
    def forward(group):
        started = monotonic()
        encoded, bindings = [], []
        for u,arm,k,_ in group:
            cell = req[u][arm][str(k)]
            q = plan['questions'][u]
            ids = label_ids(proc.tokenizer, sorted(q['row']['options']))
            if cached(cell,k,len(ids)) is not None:
                continue
            view = q['views'][arm]
            row = density.evidence(plan,u,arm)
            request = density.request(prompt(proc,row,k),row,view)
            check(fingerprint(request,ids)==cell['hash'], 'Rendered request fingerprint drift')
            encoded.append(density.verified_batch(proc,request,view,cell['tokens'],'cpu'))
            bindings.append((cell,k,ids))
        if encoded:
            batch = {k:v.to('cuda:0') for k,v in collate(encoded,proc.tokenizer.pad_token_id).items()}
            logits = model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1]
            displayed = [torch.log_softmax(vector[ids].float(),dim=-1).tolist()
                         for vector,(_,_,ids) in zip(logits,bindings,strict=True)]
            source = dict(stage=stage,worker_seconds=(monotonic()-started)/len(bindings))
            for (cell,k,_),values in zip(bindings,displayed,strict=True):
                store_score(cell,k,values,source)

    def process(group):
        try:
            forward(group)
            return
        except torch.cuda.OutOfMemoryError:
            if len(group)==1:
                raise
        torch.cuda.empty_cache()
        for job in group:
            forward([job])
    return process
