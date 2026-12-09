"""Registered request owners, fixed-padding retry and blind prediction commitment."""
import math
from pathlib import Path
from p1_common import ART,CODE,ROOT,SIZE,ARMS,M2T,receipts,shifts,reader
from context_z import check,key,sha,verified,signed

def stage_binding(split,identity,req,groups,write=False):
    base=ROOT/'prepared'/split
    root=ROOT/'reads'/split
    check(verified(base/'requests.json')==req and verified(ROOT/'batches.json')[split]==groups,
          'Stage differs from registered requests or batches')
    packet=dict(registration=identity,reader=M2T,plan=sha(base/'plan.json'),requests=key(req),batches=groups)
    for name,value in [('requests',req),('batches',packet)]:
        path=root/(name+'.json')
        if write:
            signed(path,value)
        else:
            check(verified(path)==value,'Stage binding drift '+name)

def local(r,cell,k,n,identity,stage,batch):
    obj=r.cached_receipt(cell,k,n)
    if obj is not None:
        source=obj['source']
        check((source['registration'],source['stage'],source['batch'])==(identity,stage,batch) and
              math.isfinite(source['worker_seconds']) and source['worker_seconds']>=0,'Stale P1 receipt')
    return obj

def group_proof(r,split,req,plan,group,identity):
    proofs=[]
    for u,a,k,t in group:
        cell=req[u][a][str(k)]
        check(t==cell['tokens'],'Group token drift')
        obj=local(r,cell,k,len(plan['questions'][u]['row']['options']),identity,'reads/'+split,key(group))
        proofs.append(key(obj) if obj else None)
    return proofs

def pending(r,split,req,plan,groups,identity):
    # Never shrink a partial group. Its padded forward is the registered unit.
    return [g for g in groups if None in group_proof(r,split,req,plan,g,identity)]

def complete(r,split,req,plan,group,identity):
    proofs=group_proof(r,split,req,plan,group,identity)
    check(None not in proofs,'Incomplete P1 batch')
    signed(ROOT/'reads'/split/'completed'/(key(group)+'.json'),
           dict(registration=identity,batch=key(group),receipts=proofs))

def forward(r,split,plan,req,group,proc,model,device,identity,forward_batch):
    stage='reads/'+split
    group_proof(r,split,req,plan,group,identity)
    original=r.store_score
    def store(cell,k,values,source):
        original(cell,k,values,dict(source,registration=identity,batch=key(group)))
    r.store_score=store
    try:
        forward_batch(r,stage,plan,req,group,proc,model,device)
    finally:
        r.store_score=original
    complete(r,split,req,plan,group,identity)

def archived(r,cell,k,n,ref):
    path=Path(ref['path'])
    ident=r.cache_key(cell,k)
    check(path.name==ident+'.json' and path.parent.name==ident[:2],'Incorrect archive path')
    receipts.add(path)
    check(sha(path)==ref['sha256'],'Archive file drift')
    obj=verified(path)
    check((obj['reader'],obj['cell'],obj['shift'])==(M2T,cell,k) and
          obj['source']['stage']==ref['stage'],'Archived request drift')
    r.scores_ok(obj['displayed'],n)
    return obj

def collect(identity):
    from evaluation_z import combine
    archive=verified(ROOT/'archive.json')
    batches=verified(ROOT/'batches.json')
    r=reader()
    rows={}
    for split in SIZE:
        dest=ROOT/'prepared'/split
        plan,req,pairs=(verified(dest/(n+'.json')) for n in ('plan','requests','pairs'))
        groups=batches[split]
        stage_binding(split,identity,req,groups)
        owner={}
        for group in groups:
            complete(r,split,req,plan,group,identity)
            for u,a,k,_ in group:
                owner[r.cache_key(req[u][a][str(k)],k)]=key(group)
        data=rows[split]={}
        for u,q in plan['questions'].items():
            opts=sorted(q['row']['options'])
            ks=shifts(len(opts))
            preds,reads={},{}
            for a in ARMS:
                values=[]
                for k in ks:
                    cell=req[u][a][str(k)]
                    ident=r.cache_key(cell,k)
                    obj=(archived(r,cell,k,len(opts),archive[ident]) if ident in archive else
                         local(r,cell,k,len(opts),identity,'reads/'+split,owner[ident]))
                    check(obj is not None,'Missing prediction input')
                    values.append(obj['displayed'])
                aligned=combine(values,ks)
                reads[a]=aligned
                preds[a]=max(range(len(opts)),key=aligned.__getitem__)
            data[u]=dict(video=q['row']['video_id'],options=opts,timed=pairs[u]['anchor'] is not None,
                         reads=reads,predictions=preds)
    return rows

def binding(rows,identity):
    check(rows.keys()==SIZE.keys(),'Incomplete P1 splits')
    preds={}
    for split,n in SIZE.items():
        ref=verified(ROOT/'prepared'/split/'plan.json')['questions']
        pairs=verified(ROOT/'prepared'/split/'pairs.json')
        check(len(rows[split])==n and ref.keys()==rows[split].keys(),'Incomplete prediction census')
        preds[split]={}
        for u,row in rows[split].items():
            q=ref[u]['row']
            opts=sorted(q['options'])
            check(row['video']==q['video_id'] and row['options']==opts and
                  row['timed']==(pairs[u]['anchor'] is not None) and
                  set(row['reads'])==set(ARMS)==set(row['predictions']),'Prediction binding')
            for a,v in row['reads'].items():
                check(len(v)==len(opts) and all(map(math.isfinite,v)) and type(row['predictions'][a]) is int
                      and row['predictions'][a]==max(range(len(opts)),key=v.__getitem__),'Invalid prediction')
            preds[split][u]=row['predictions']
    return preds,dict(registration=identity,rows=key(rows),predictions=key(preds))

def commit(rows,identity):
    preds,packet=binding(rows,identity)
    signed(ROOT/'blind-questions.json',rows)
    signed(ROOT/'predictions.json',preds)
    signed(ROOT/'commit.json',packet)
