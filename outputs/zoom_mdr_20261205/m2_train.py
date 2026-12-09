"""Two single-device S7-guarded ranks with update-boundary checkpointing."""
from contextlib import nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from context_z import ART, HERE, check, key, sha, signed, verified
from m2_adapter import files, finished
from m2_curves import write_curves
from m2_data import GROUPS, NB, PREP, example, fit_data, reader, recipe, trainer
from gates import registration, authorize, smoke_learning, validate_smoke, successful_smoke

def windows(entries):
    shards = [entries[r::2] for r in range(2)]
    ids = [{x['uid'] for x in shard} for shard in shards]
    check(len(entries)==2940 and all(len(s)==1470 for s in ids) and ids[0].isdisjoint(ids[1]),'DDP shards')
    batches = [[s[i:i+8] for i in range(0,len(s),8)] for s in shards]
    check(all(list(map(len,b))==[8]*183+[6] for b in batches),'Accumulation windows')
    return batches

def continuation(base,path):
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    import torch
    model = PeftModel.from_pretrained(base,str(path),is_trainable=True)
    loaded = get_peft_model_state_dict(model)
    with safe_open(path/'adapter_model.safetensors',framework='pt',device='cpu') as f:
        check(set(f.keys())==set(loaded),'Adapter tensor names')
        for name,value in loaded.items():
            check(torch.equal(value.detach().cpu(),f.get_tensor(name)),'Adapter tensor drift '+name)
    params = [p for p in model.parameters() if p.requires_grad]
    check(len(params)==len(loaded),'Unexpected trainable parameters')
    optimizer = torch.optim.AdamW(params,lr=2e-5,weight_decay=.01)
    check(not optimizer.state,'Continuation must start with fresh AdamW')
    return model,optimizer

def schedule(optimizer):
    from transformers import get_cosine_schedule_with_warmup
    return get_cosine_schedule_with_warmup(optimizer,math.ceil(368*.03),368)

def adapter_change(model,source,checksum=False):
    from peft import get_peft_model_state_dict
    import torch
    from safetensors import safe_open
    digest = hashlib.sha256()
    changed,maximum = 0,0.
    tensors = get_peft_model_state_dict(model)
    with safe_open(source,framework='pt',device='cpu') as f:
        check(set(f.keys())==set(tensors),'Adapter tensor names changed')
        for name in sorted(tensors):
            tensor = tensors[name].detach().cpu().contiguous()
            delta = (tensor-f.get_tensor(name)).abs().max().item()
            changed += int(delta>0)
            maximum = max(maximum,delta)
            if checksum:
                digest.update(name.encode()+b'\0')
                digest.update(tensor.view(-1).view(torch.uint8).numpy())
    check(changed>0 and maximum>0,'Adapter unchanged after positive-LR training')
    proof = dict(changed_tensors=changed,max_abs_change=maximum)
    if checksum:
        proof['checksum'] = digest.hexdigest()
    return proof

def restore(model,opt,sched,state):
    import torch
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    updates = state['updates']
    check(updates==len(state['history']) and state['history'][-1]['step']==updates,'Checkpoint step mismatch')
    # Compute the uninterrupted next LR from the fresh, registered schedule before loading state.
    expected_lr = sched.base_lrs[0]*sched.lr_lambdas[0](updates)
    saved = state['adapter']
    set_peft_model_state_dict(model,dict(saved))
    actual = get_peft_model_state_dict(model)
    check(actual.keys()==saved.keys(),'Restored adapter keys')
    for name,value in actual.items():
        a,b = value.detach().cpu().contiguous(), saved[name].detach().cpu().contiguous()
        check(a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.view(torch.uint8),b.view(torch.uint8)),
              'Restored adapter bytes differ: '+name)
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    params = [p for group in opt.param_groups for p in group['params']]
    check(set(params)==set(opt.state) and all(opt.state[p]['step'].item()==updates for p in params),
          'Restored optimizer step mismatch')
    check(sched.last_epoch==updates,'Restored scheduler position mismatch')
    check([g['lr'] for g in opt.param_groups]==sched.get_last_lr()==[expected_lr],'Restored LR mismatch')
    return dict(exact_tensors=len(actual),optimizer_states=len(params),optimizer_step=updates,
                last_epoch=sched.last_epoch,next_lr=expected_lr)

def gather_proof(local):
    import torch.distributed as dist
    ranks = [None]*dist.get_world_size()
    dist.all_gather_object(ranks,local)
    return ranks

def write_checkpoint(path,state):
    import torch
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-checkpoint-',delete=False) as f:
        try:
            torch.save(state,f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)

def train_rank(stage,rank,card,store):
    authorize(stage)
    import hardware
    hardware.ART,hardware.CODE = ART/'m2-controller',HERE
    hardware.guard(card)
    import torch
    import torch.distributed as dist
    from transformers import set_seed
    from torch.nn.parallel import DistributedDataParallel
    check(torch.cuda.is_bf16_supported(),'BF16 required')
    torch.cuda.set_device(0)
    dist.init_process_group('nccl',init_method=Path(store).as_uri(),rank=rank,world_size=2,
                            device_id=torch.device('cuda:0'))
    set_seed(42)
    a = recipe()
    base,_,_,_ = trainer().load_training_backend(a)
    base.config.use_cache = base.config.text_config.use_cache = False
    check(all(torch.isfinite(block).all().item() for p in base.parameters()
              for block in p.detach().reshape(-1).split(4<<20)),'Nonfinite initial model')
    base.to('cuda:0')
    source = NB/'adapter_model.safetensors'
    digest = sha(source)
    check(digest==verified(HERE/'registration.json')['reader_solver'][str(source)],'nb-s42 source drift')
    model,opt = continuation(base,NB)
    cfg = model.peft_config['default']
    check((cfg.r,cfg.lora_alpha,cfg.lora_dropout)==(64,128,.05),'LoRA recipe')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    ddp = DistributedDataParallel(model,device_ids=[0],broadcast_buffers=False)
    ddp.train()
    context = dict(registration=registration(),stage=stage,source=digest,manifest=sha(PREP/'manifest.json'))
    train_updates(ART/stage,rank,ddp,opt,context)
    dist.barrier()
    dist.destroy_process_group()

def train_updates(root,rank,ddp,opt,context):
    import torch
    import torch.distributed as dist
    from transformers import set_seed
    from peft import get_peft_model_state_dict
    model = ddp.module
    source = NB/'adapter_model.safetensors'
    smoke = context['stage']=='m2smoke'
    target = 20 if smoke else 368
    sched = schedule(opt)
    params = [p for p in model.parameters() if p.requires_grad]
    checkpoint = root/'last.pt'
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        check(state['context']==context,'Stale checkpoint')
        restored = gather_proof(restore(model,opt,sched,state))
        history = state['history']
        check(len(history)<=target,'Checkpoint exceeds stage target')
        cpu,cuda = state['rng'][rank]
        del state
        if rank==0 and smoke and len(history)==10:
            signed(root/'resume.json',dict(step=10,checkpoint=sha(checkpoint),ranks=restored))
    if len(history)<target:
        proc = reader.processor()
        data = fit_data()
        plan = verified(PREP/'manifest.json')
        lengths = verified(PREP/'lengths.json')
        check(lengths['manifest']==context['manifest'] and lengths['count']==5880 and lengths['truncated']==0,
              'Incomplete length census')
        grids = verified(PREP/'grids.json')
        batches = [windows(epoch)[rank] for epoch in plan['epochs']]
        expected = [{e['uid']:n for e,n in zip(epoch,ls,strict=True)}
                    for epoch,ls in zip(plan['epochs'],lengths['lengths'],strict=True)]
    set_seed(42+rank)
    if history:
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
    if rank==0:
        (root/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
    for index in range(len(history),target):
        step = index+1
        epoch,within = divmod(index,184)
        batch = batches[epoch][within]
        sums = torch.zeros(9,device='cuda',dtype=torch.float64)
        start = time.monotonic()
        for i,entry in enumerate(batch):
            encoded = example(entry,data,proc,encode=True,grids=grids[epoch][entry['uid']]).to('cuda:0')
            n = encoded['input_ids'].shape[1]
            check(n==expected[epoch][entry['uid']],'Census mismatch')
            with (ddp.no_sync() if i+1<len(batch) else nullcontext()):
                with torch.autocast('cuda',torch.bfloat16):
                    loss = trainer().AnswerOnlyTrainer.compute_loss(None,ddp,encoded)
                check(torch.isfinite(loss).item(),'Nonfinite training loss')
                (loss/len(batch)).backward()
            g = GROUPS.index(entry['group'])
            sums[g] += loss.detach()
            sums[4+g] += 1
            sums[-1] += n
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if smoke:
            check(norm.item()>0,'Zero smoke gradient')
        lr = opt.param_groups[0]['lr']
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        check(torch.stack([torch.isfinite(p).all() for p in params]).all().item(),'Nonfinite adapter parameter')
        dist.all_reduce(sums)
        elapsed = torch.tensor(time.monotonic()-start,device='cuda',dtype=torch.float64)
        dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
        stats = sums.tolist()
        record = dict(step=step,epoch=epoch,examples=2*len(batch),loss=sum(stats[:4])/(2*len(batch)),
                      grad_norm=norm.item(),lr=lr,seconds=elapsed.item(),tokens_per_second=stats[-1]/elapsed.item(),
                      group_loss={g:stats[j]/stats[4+j] for j,g in enumerate(GROUPS) if stats[4+j]})
        if lr>0 and not any(s['lr']>0 for s in history):
            record['adapter_change'] = gather_proof(adapter_change(model,source))
        if smoke and step==target:
            final = gather_proof(adapter_change(model,source,checksum=True))
            check(final[0]['checksum']==final[1]['checksum'],'Final rank adapters differ')
            record['final_adapter_change'] = final
        history.append(record)
        if rank==0:
            with (root/'steps.jsonl').open('a') as f:
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
        if step%50==0 or step%184==0 or step==target or (smoke and step==10):
            rng = [None,None]
            dist.all_gather_object(rng,[torch.get_rng_state(),torch.cuda.get_rng_state()])
            if rank==0:
                write_checkpoint(checkpoint,dict(context=context,updates=step,adapter=get_peft_model_state_dict(model),
                              optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history,rng=rng))
            dist.barrier()
            if smoke and step==10:
                dist.destroy_process_group()
                raise SystemExit(76)
    if rank==0:
        proof = {}
        if smoke:
            check((root/'resume.json').exists() and set.union(*(set(s['group_loss']) for s in history))==set(GROUPS),
                  'Incomplete crash/resume smoke')
            proof = smoke_learning(history)
        model.save_pretrained(root/'adapter',save_embedding_layers=False)
        pins = files(root/'adapter')
        signed(root/'finished.json',dict(context,updates=target,files=pins,adapter_digest=key(pins),
               seconds_per_update=sum(s['seconds'] for s in history)/len(history),steps_sha256=sha(root/'steps.jsonl'),**proof))

def ranks(stage,cards):
    import hardware
    root = ART/stage
    root.mkdir(parents=True,exist_ok=True)
    check(len(cards)==2 and all(hardware.clear(c) for c in cards),'Two admitted idle GPUs required')
    store = root/('rdzv-'+uuid.uuid4().hex)
    procs = {}
    try:
        for rank,card in enumerate(sorted(cards)):
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       S7_CONTROLLER=str(os.getpid()))
            with (root/f'rank-{rank}.log').open('a') as f:
                procs[card] = subprocess.Popen([sys.executable,'-Bu',__file__,stage,str(rank),str(card),str(store)],
                          stdout=f,stderr=subprocess.STDOUT,env=env)
        while True:
            codes = [p.poll() for p in procs.values()]
            check(all(v in (None,0,76) for v in codes),'DDP worker failed. Inspect '+str(root/'rank-*.log'))
            if all(v is not None for v in codes):
                check(len(set(codes))==1,'DDP ranks exited inconsistently')
                return codes[0]
            check(all(p.poll() is not None or hardware.clear(c,p.pid) for c,p in procs.items()),'Lost GPU admission')
            time.sleep(2)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        store.unlink(missing_ok=True)

def smoke_requests():
    from layouts import build
    from smoke_data import data_for
    from method import hashed
    import numpy as np
    from m2_data import v4
    from runtime_z import setup
    with np.load(v4.EVIDENCE/'evidence-train.npz') as b:
        counts = dict(zip(b['uids'].tolist(),b['nopts'].tolist(),strict=True))
    selected = sorted(verified(ART/'s1.json')['subset'],key=hashed)[:8]
    data = data_for('fit',{u:counts[u] for u in selected},[])
    plan = build(data,['M2T-S1'])
    r = setup('m2smoke/parity')
    shifts = {u:r.v4.shifts(len(row['options'])) for u,row in data['rows'].items()}
    return plan,r.make_requests(plan,shifts)

def run(stage,cards):
    authorize(stage)
    root = ART/stage
    smoke = stage=='m2smoke'
    published = smoke and (root/'report.json').exists()
    if published:
        report = successful_smoke(ART,registration())
    else:
        if not (root/'finished.json').exists():
            rc = ranks(stage,cards)
            if rc==76 and smoke:
                rc = ranks(stage,cards)
            check(rc==0,'Unexpected DDP exit')
        finished(ART,smoke=smoke)
        report = verified(root/'finished.json')
    try:
        if not (root/'curves.svg').is_file():
            write_curves(root,GROUPS)
    except Exception:
        logging.exception('Could not write %s from the finished step log',root/'curves.svg')
    if smoke:
        if not published:
            from smoke_probe import probe
            plan,requests = smoke_requests()
            parity = probe(plan,requests,cards,'m2smoke/parity','M2T-S1')
            report = dict(report,parity=parity,resume=verified(root/'resume.json'))
            validate_smoke(report,registration())
            signed(root/'report.json',report)
        if (root/'adapter').exists():
            shutil.rmtree(root/'adapter')
        (root/'last.pt').unlink(missing_ok=True)
        for pending in root.glob('.pending-checkpoint-*'):
            pending.unlink()
    return report

if __name__=='__main__':
    stage,rank,card,store = sys.argv[1:]
    check(stage in ('m2train','m2smoke') and int(rank) in (0,1),'Unknown training rank')
    train_rank(stage,int(rank),int(card),store)
