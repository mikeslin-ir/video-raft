"""S7 physical-card worker for registered T2 reader batches."""
import os
import sqlite3
import sys
from contextlib import closing
from time import monotonic
from t2_common import (ARMS, READERS, ROOT, ZOOM, check, hardware, install, key, reader,
                       registration, signed, verified)
from t2_state import bundle_path,publish

def forward(r,proc,model,plan,req,group,device='cuda:0'):
    import torch
    encoded,labels=[],[]
    for u,a,k,_ in group:
        q=plan['questions'][u]
        cell=req[u][a][str(k)]
        view=q['views'][a]
        row=r.density.evidence(plan,u,a)
        ids=r.label_ids(proc.tokenizer,sorted(row['options']))
        rendered=r.density.request(r.prompt(proc,row,k),row,view)
        check(r.fingerprint(rendered,ids)==cell['hash'],'Rendered request drift')
        encoded.append(r.density.verified_batch(proc,rendered,view,cell['tokens'],'cpu'))
        labels.append(ids)
    with torch.inference_mode():
        batch={k:v.to(device) for k,v in r.collate(encoded,proc.tokenizer.pad_token_id).items()}
        logits=model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1]
        return [torch.log_softmax(vector[ids].float(),dim=-1).tolist() for vector,ids in zip(logits,labels,strict=True)]

def with_oom_retry(group,evaluate,oom,clear):
    try:
        return 'batch',evaluate(group)
    except oom:
        if len(group)==1:
            raise
    clear()
    return 'oom-single',[evaluate([job])[0] for job in group]

def load_model(r):
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from peft import PeftModel
    cfg=r.read(r.v4.CFG)
    model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,
              attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True)
    return PeftModel.from_pretrained(model,cfg['adapter'],autocast_adapter_dtype=False).eval()

def run(arm,task,card):
    install('worker')
    import runtime_z
    from context_z import module_file
    check(arm in ARMS and task=='reader' and not (ROOT/'commit.json').exists(),'Invalid worker dispatch')
    from t2_common import runtime
    runtime()
    hw=hardware()
    hw.guard(card)
    reg=registration()
    check(verified(ROOT/'run.json')==dict(registration=reg),'Run registration mismatch')
    plan,req,groups=(verified(ROOT/(n+'.json')) for n in ('plan','requests','batches'))
    allowed={key(g) for g in groups[arm]}
    r=reader(arm)
    proc,model=r.processor(),load_model(r)
    import torch
    def process(group):
        check(key(group) in allowed,'Unregistered batch')
        path=bundle_path(ROOT,arm,group)
        if path.exists():
            packet=verified(path)
        else:
            start=monotonic()
            mode,values=with_oom_retry(group,lambda g:forward(r,proc,model,plan,req,g),
                                       torch.cuda.OutOfMemoryError,torch.cuda.empty_cache)
            for (uid,_,_,_),v in zip(group,values,strict=True):
                r.scores_ok(v,len(plan['questions'][uid]['row']['options']))
            packet=signed(path,dict(registration=reg,reader=READERS[arm],group=group,mode=mode,
                                    displayed=values,seconds=monotonic()-start))
        publish(ROOT,arm,group,packet,plan,req,reg)
    drain=module_file('t2_zoom_drain',ZOOM/'worker.py').drain
    with closing(sqlite3.connect(ROOT/arm/'reader-queue.sqlite',timeout=120)) as db:
        drain(db,card,process,lambda:hw.clear(card,os.getpid()))

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
