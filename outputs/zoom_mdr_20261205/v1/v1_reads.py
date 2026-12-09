"""Registered request bindings and fixed batch membership across crashes."""
import math
from time import monotonic
from v1_common import ARMS, ROOT, STAGES, check, key, reader, signed, verified
from evaluation_z import combine

def batch_plan(req):
    """A5 length buckets in arm order. Equal model/cell/shift uses the first owner."""
    seen, batches = set(),{}
    for a in ARMS:
        r = reader(a)
        jobs = []
        for u in sorted(req):
            for ks,cell in req[u][a].items():
                k = int(ks)
                ident = r.cache_key(cell,k)
                if ident not in seen:
                    jobs.append([u,a,k,cell['tokens']])
                    seen.add(ident)
        batches[a] = r.length_batches(jobs)
    return batches

def pending_groups(groups,missing):
    wanted = {tuple(job) for job in missing}
    selected = [g for g in groups if any(tuple(j) in wanted for j in g)]
    check(wanted <= {tuple(j) for g in selected for j in g},'Unregistered retry request')
    return selected

def bind_stage(root,identity,reg,arm,req,groups,write=False):
    check(key(groups)==reg['batches'][arm],'Unregistered batch shapes')
    projection = {u:{arm:c[arm]} for u,c in req.items()}
    check(key(projection)==reg['arm_requests'][arm],'Stale arm requests')
    manifest = dict(registration=identity, plan=reg['prepared']['plan'], requests=key(projection),
                    reader=reg['readers'][arm],batches=groups)
    for name,expected in [('requests',projection),('batches',manifest)]:
        path = root/(name+'.json')
        if write:
            signed(path,expected)
        else:
            check(verified(path)==expected,'Stale stage '+name)
    return projection

def receipt(r,cell,k,n,identity):
    obj = r.cached_receipt(cell,k,n)
    if obj is not None:
        src = obj['source']
        check(src['registration']==identity and src['stage'] in STAGES.values() and
              math.isfinite(src['worker_seconds']) and src['worker_seconds']>=0,'Stale or invalid receipt')
    return obj

def complete_group(root,r,req,group,identity):
    hashes = []
    for u,a,k,_ in group:
        hit = receipt(r,req[u][a][str(k)],k,4,identity)
        check(hit is not None and hit['source']['batch']==key(group) and hit['source']['stage']==STAGES[a],
              'Incomplete or stale batch')
        hashes.append(key(hit))
    signed(root/'completed'/(key(group)+'.json'),dict(registration=identity,batch=key(group),receipts=hashes))

def forward_group(r,plan,req,group,proc,model,device,identity):
    """A5 forward_batch with a V1 registration and fixed group on each receipt."""
    import torch
    start = monotonic()
    encoded, bindings = [],[]
    for u,a,k,_ in group:
        q = plan['questions'][u]
        cell = req[u][a][str(k)]
        ids = r.label_ids(proc.tokenizer,sorted(q['row']['options']))
        view = q['views'][a]
        row = r.density.evidence(plan,u,a)
        rendered = r.density.request(r.prompt(proc,row,k),row,view)
        check(r.fingerprint(rendered,ids)==cell['hash'],'Rendered request fingerprint drift')
        encoded.append(r.density.verified_batch(proc,rendered,view,cell['tokens'],'cpu'))
        bindings.append((cell,k,ids))
    with torch.inference_mode():
        batch = {k:v.to(device) for k,v in r.collate(encoded,proc.tokenizer.pad_token_id).items()}
        logits = model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1]
        displayed = [torch.log_softmax(vec[ids].float(),dim=-1).tolist()
                     for vec,(_,_,ids) in zip(logits,bindings,strict=True)]
    src = dict(registration=identity,stage=STAGES[group[0][1]],batch=key(group),
               worker_seconds=(monotonic()-start)/len(group))
    for (cell,k,ids),values in zip(bindings,displayed,strict=True):
        if receipt(r,cell,k,len(ids),identity) is None:
            r.store_score(cell,k,values,src)

def acquire(arm,plan,req,groups,cards,identity,reg):
    stage = STAGES[arm]
    root = ROOT/stage
    r = reader(arm)
    projection = bind_stage(root,identity,reg,arm,req,groups,write=True)
    missing,_ = r.schedule(plan,projection,dry=True)
    retry = pending_groups(groups,missing)
    if retry:
        r.verify_solver()
        r.hardware().launch_workers(stage,'reader',retry,cards)
    for group in groups:
        complete_group(root,r,req,group,identity)

def collect(plan,req,identity):
    rows = {u:dict(video=q['row']['video_id'], options=sorted(q['row']['options']),
                   strata=q['strata'],reads={},predictions={},resources={}) for u,q in plan['questions'].items()}
    for arm in ARMS:
        r = reader(arm)
        for u,row in rows.items():
            shifts = r.v4.shifts(len(row['options']))
            values,seconds,tokens = [],0.,0
            for k in shifts:
                cell = req[u][arm][str(k)]
                hit = receipt(r,cell,k,len(row['options']),identity)
                check(hit is not None,'Missing receipt '+u)
                values.append(hit['displayed'])
                seconds += hit['source']['worker_seconds']
                tokens += cell['tokens']
            aligned = combine(values,shifts)
            row['reads'][arm] = aligned
            row['predictions'][arm] = max(range(len(aligned)),key=aligned.__getitem__)
            row['resources'][arm] = dict(visual_tokens=len(shifts)*plan['questions'][u]['views'][arm]['visual_tokens'],
                                         reader_seconds=seconds,total_tokens=tokens,rotations=len(shifts),
                                         truncated=sum(c['tokens']>32768 for c in req[u][arm].values()))
    return rows
