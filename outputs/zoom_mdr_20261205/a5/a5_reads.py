"""Exact receipt census, stable queue batches and per-question read accounting."""
from pathlib import Path
from time import monotonic
from a5_common import (A4, NEW, R16, ROOT, S1, STAGES, Z, check, key, reader,
                       signed, verified)
from a5_plan import lengths
from evaluation_z import combine

def census(plan,req,shifts,limit,blind):
    reference = verified(A4/'reads/trained/requests.json')
    timing = {arm:verified(A4/'reads'/phase/'reader-time.json') for arm,phase in
              ((S1,'trained'),(R16,'base'))}
    # R16 doubles R8's clips and per-clip prompt. Hybrid uses the observed A4 trained rate.
    trained_rate = timing[S1]['worker_seconds']/timing[S1]['new']
    rates = {arm:trained_rate for arm in NEW}
    rates[R16] = 2*timing[R16]['worker_seconds']/timing[R16]['new']
    check(req.keys()==plan['questions'].keys()==shifts.keys()==blind.keys(), 'Request population drift')
    report, seen = {},set()
    for arm in NEW:
        r = reader(arm)
        counts = dict(logical=0,fresh=0,a4_reused=0,a5_cached=0,shared=0)
        all_cells = []
        for u,q in plan['questions'].items():
            cells = req[u][arm]
            check(set(cells)==set(map(str,shifts[u])), 'Missing rotations')
            same_pair = arm != R16 and q['views'][arm]['clips'][-2:] == blind[u]['pair_clips']
            if same_pair:
                check(cells==reference[u][Z], 'A4 identical pair rendered differently '+u)
            n = len(q['row']['options'])
            for shift,cell in cells.items():
                k = int(shift)
                ident = r.cache_key(cell,k)
                counts['logical'] += 1
                all_cells.append(cell)
                hit = r.archive(cell,k,n)
                if same_pair:
                    check(hit is not None, 'Missing A4 receipt for matching pair')
                if hit:
                    counts['a4_reused'] += 1
                elif r.cached_receipt(cell,k,n) is not None:
                    counts['a5_cached'] += 1
                elif ident in seen:
                    counts['shared'] += 1
                else:
                    counts['fresh'] += 1
                seen.add(ident)
        counts.update(lengths(all_cells,limit),reused=counts['logical']-counts['fresh'],
                      seconds_per_fresh=rates[arm],gpu_hours=counts['fresh']*rates[arm]/3600)
        report[arm] = counts
    return report

def arm_plan(plan,arm):
    questions = {u:dict(row=q['row'],views={arm:q['views'][arm]}) for u,q in plan['questions'].items()}
    used = {c for q in questions.values() for c in q['views'][arm]['clips']}
    return dict(questions=questions,clips={c:plan['clips'][c] for c in sorted(used)})

def batch_binding(identity,r,plan,req,batches):
    return dict(registration=identity,reader=r.reader_id(),plan=key(plan),requests=key(req),batches=batches)

def complete_batch(root,identity,r,plan,req,group):
    batch_id = key(group)
    proofs = []
    for u,a,k,_ in group:
        cell = req[u][a][str(k)]
        receipt = r.cached_receipt(cell,k,len(plan['questions'][u]['row']['options']))
        check(receipt is not None,'Incomplete batch')
        proofs.append(key(receipt))
    signed(root/'completed'/f'{batch_id}.json',dict(registration=identity,batch=batch_id,receipts=proofs))

def forward_batch(r, stage, plan, req, group, proc, model, device):
    """Run one manifest group, including durable members that determine padding."""
    import torch
    started = monotonic()
    encoded, bindings = [], []
    for uid, arm, shift, _ in group:
        cell = req[uid][arm][str(shift)]
        question = plan['questions'][uid]
        ids = r.label_ids(proc.tokenizer, sorted(question['row']['options']))
        view = question['views'][arm]
        row = r.density.evidence(plan, uid, arm)
        request = r.density.request(r.prompt(proc, row, shift), row, view)
        check(r.fingerprint(request, ids) == cell['hash'], 'Rendered request fingerprint drift')
        encoded.append(r.density.verified_batch(proc, request, view, cell['tokens'], 'cpu'))
        bindings.append((cell, shift, ids))

    with torch.inference_mode():
        batch = {k: v.to(device) for k, v in r.collate(encoded, proc.tokenizer.pad_token_id).items()}
        logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1]
        displayed = [torch.log_softmax(vector[ids].float(), dim=-1).tolist()
                     for vector, (_, _, ids) in zip(logits, bindings, strict=True)]
    source = dict(stage=stage, worker_seconds=(monotonic() - started) / len(group))
    for (cell, shift, ids), values in zip(bindings, displayed, strict=True):
        if r.cached_receipt(cell, shift, len(ids)) is None:
            r.store_score(cell, shift, values, source)

def acquire(arm,plan,req,shifts,cards,identity):
    stage = STAGES[arm]
    root = ROOT/stage
    r = reader(arm)
    signed(root/'requests.json',req)
    jobs,_ = r.schedule(plan,req,dry=True)
    path = root/'batches.json'
    if path.exists():
        packet = verified(path)
        batches = packet['batches']
        check(packet==batch_binding(identity,r,plan,req,batches), 'Stale batch plan')
    else:
        batches = r.length_batches(jobs)
        signed(path,batch_binding(identity,r,plan,req,batches))
    def pending(missing):
        wanted = set(map(tuple,missing))
        selected = [group for group in batches if any(tuple(j) in wanted for j in group)]
        check(wanted <= {tuple(j) for group in selected for j in group}, 'Unregistered pending request')
        return selected
    r.length_batches = pending
    # A4 verifies the fingerprint and actual processor length at each fresh forward.
    result = r.acquire(stage,plan,shifts,cards,known=req)
    # Recover a crash after the final score was made durable but before the batch marker.
    for group in batches:
        complete_batch(root,identity,r,plan,req,group)
    return read_metrics(arm,plan,req,shifts,result,r)

def read_metrics(arm,plan,req,shifts,result,r):
    rows = {}
    for u,q in plan['questions'].items():
        view = q['views'][arm]
        values = result[u][arm]
        stats = dict(calls=len(values),visual_tokens=len(values)*view['visual_tokens'],total_tokens=0,
                     timed_calls=0,measured_reader_seconds=0.)
        for k in shifts[u]:
            cell = req[u][arm][str(k)]
            receipt = r.cached_receipt(cell,k,len(q['row']['options']))
            source = receipt['source']
            if 'archive' in source:
                hit = r.archive(cell,k,len(q['row']['options']))
                check(hit and hit==(receipt['displayed'],source), 'Archived receipt drift')
                source = verified(Path(source['archive']))['source']
            if 'worker_seconds' in source:
                stats['timed_calls'] += 1
                stats['measured_reader_seconds'] += source['worker_seconds']
            stats['total_tokens'] += cell['tokens']
        rows[u] = combine(values,shifts[u]),stats
    return rows
