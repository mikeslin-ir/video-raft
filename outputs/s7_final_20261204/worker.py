"""Guarded S7 reader and LV text encoder. All work is reconstructible from receipts."""
import os
import sys
from s7 import *
from contextlib import closing
from functools import lru_cache
import sqlite3

def reader(stage,identity):
    from s7_state import stage_inputs,put_score,score
    plan,req,_ = stage_inputs(stage,identity)
    density = use_density()
    from shared import CFG
    from s7_plan import prompts
    from hf import probabilities,fingerprint
    from stage0_vendor.options import label_ids
    from peft import PeftModel
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    import torch
    cfg = read(CFG)
    proc = AutoProcessor.from_pretrained(cfg['adapter'],local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True)
    model = PeftModel.from_pretrained(base,cfg['adapter'],autocast_adapter_dtype=False).eval()

    @lru_cache(32)
    def render(u,a):
        row = density.evidence(plan,u,a)
        return row,dict(prompts(proc,row)),label_ids(proc.tokenizer,sorted(row['options']))

    @torch.inference_mode()
    def process(job):
        u,a,k,_ = job
        row,text,ids = render(u,a)
        cell = req[u][a][str(k)]
        if score(ART/stage,identity,cell,len(ids)) is None:
            v = plan['questions'][u]['views'][a]
            request = density.request(text[k],row,v)
            check(fingerprint(request,ids)==cell['hash'],'Rendered request drift')
            batch = density.verified_batch(proc,request,v,cell['tokens'],'cuda:0')
            put_score(ART/stage,identity,cell,probabilities(model,batch,ids),'S7 reader')
    return process

def encoder(name,identity):
    from s7_features import local_db,shard
    from s7_encoders import batch_encoder
    encode = batch_encoder(name)

    def process(items):
        raw = encode(items)
        for part in sorted({shard(*item) for item in items}):
            records = [(role,text,v.tobytes()) for (role,text),v in zip(items,raw) if shard(role,text)==part]
            store(part,records)

    def store(part,records):
        with closing(sqlite3.connect(local_db(name,part),timeout=120)) as db, db:
            db.execute('begin immediate')
            db.execute('create table if not exists metadata(freeze text primary key)')
            db.execute('insert or ignore into metadata values(?)',(identity,))
            check(db.execute('select freeze from metadata').fetchall()==[(identity,)],'Feature cache freeze')
            db.execute('create table if not exists vectors(role text,text text,vec blob,primary key(role,text))')
            db.executemany('insert or ignore into vectors values(?,?,?)',
                           records)
    return process

def main(stage,task,card):
    from hardware import clear,guard
    from s7_state import frozen,gate,dispatch_allowed
    identity = frozen()
    gate(ART,stage,identity)
    dispatch_allowed(stage if task=='reader' else 'features',identity)
    guard(card)
    check(task=='reader' or (stage=='lvbench' and task in ('siglip','qwen')),'Unknown worker task')
    process = reader(stage,identity) if task=='reader' else encoder(task,identity)
    with closing(sqlite3.connect(ART/stage/(task+'-queue.sqlite'),timeout=120)) as db:
        while clear(card,os.getpid()):
            with db:
                db.execute('begin immediate')
                job = db.execute('select id,payload from jobs where owner is null and done=0 order by id limit 1').fetchone()
                if job is None:
                    return
                db.execute('update jobs set owner=? where id=?',(card,job[0]))
            process(json.loads(job[1]))
            with db:
                db.execute('update jobs set done=1 where id=?',(job[0],))
        raise SystemExit(75)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
