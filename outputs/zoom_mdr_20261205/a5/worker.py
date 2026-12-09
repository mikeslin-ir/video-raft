"""Drain only an admitted A5 reader stage with its frozen batch manifest."""
import sqlite3
import os
import sys
from contextlib import closing
sys.dont_write_bytecode = True
from a5_common import (HERE,ROOT,STAGES,check,hardware,key,module_file,reader,registration,
                       verified)
from a5_reads import batch_binding, complete_batch, forward_batch

def load_model(r):
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from peft import PeftModel
    cfg = r.read(r.v4.CFG)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg['model'], torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 'cuda:0'}, local_files_only=True)
    return PeftModel.from_pretrained(base, cfg['adapter'], autocast_adapter_dtype=False).eval()

def run(stage,task,card):
    arm = next(a for a,s in STAGES.items() if s==stage)
    check(task=='reader' and not (ROOT/'commit.json').exists(), 'Closed or invalid A5 worker')
    identity = registration()
    check(verified(ROOT/'run.json')['registration']==identity, 'Unregistered A5 launch')
    hw = hardware()
    hw.guard(card)
    r = reader(arm)
    run_root = ROOT/stage
    plan,req,packet = (verified(run_root/f'{p}.json') for p in ('plan','requests','batches'))
    check(packet==batch_binding(identity,r,plan,req,packet['batches']), 'Batch manifest drift')
    groups = {key(g) for g in packet['batches']}
    proc, model = r.processor(), load_model(r)
    def process(group):
        batch_id = key(group)
        check(batch_id in groups, 'Unregistered worker batch')
        forward_batch(r, stage, plan, req, group, proc, model, 'cuda:0')
        complete_batch(run_root,identity,r,plan,req,group)
    drain = module_file('a5_study_worker',HERE/'worker.py').drain
    with closing(sqlite3.connect(run_root/'reader-queue.sqlite',timeout=120)) as db:
        drain(db,card,process,lambda:hw.clear(card,os.getpid()))

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
