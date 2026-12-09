"""Stage 0 v3 HF worker adapted to frozen density requests and per-request work stealing."""
def main(run,stage,card,density):
    import json
    import os
    import sqlite3
    import time
    from study import CFG, require, read, object_hash, Path, selector_freeze, ART, sha
    if stage=='val4':
        selector_freeze(density,'final')
    run = Path(run)
    packet = read(run/'freeze.json')
    require((packet['density'],packet['stage'])==(density,stage),'Worker freeze mismatch')
    if stage=='val4':
        final = ART/density/'final-freeze.json'
        require(packet['files'].get(str(final))==sha(final),'Stale Stage-4 scoring freeze')
    require(card in (2,3) and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and
            os.environ['CUDA_VISIBLE_DEVICES']==str(card), 'Worker mask')
    from scoring import claim,alias
    from density import evidence,prompts,request,verified_batch
    from stage0_vendor.options import label_ids
    from stage0_vendor.admission import CARDS
    from hf import fingerprint,align,probabilities
    from records import store
    import torch
    from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
    from peft import PeftModel
    from functools import lru_cache
    require(torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
            == CARDS[card].removeprefix('GPU-'), 'Physical GPU mismatch')
    cfg = read(CFG)
    identity = object_hash(packet)
    plan,requests = (read(run/f) for f in ('manifest.json','requests.json'))
    proc = AutoProcessor.from_pretrained(cfg['adapter'],local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True)
    model = PeftModel.from_pretrained(base,cfg['adapter'],autocast_adapter_dtype=False).eval()

    @lru_cache(64)
    def render(u,arm):
        row = evidence(plan,u,arm)
        return row,dict(prompts(proc,row)),label_ids(proc.tokenizer,sorted(row['options']))

    with sqlite3.connect(run/(stage+'-queue.db'),timeout=60) as db, torch.inference_mode():
        while (job := claim(db,card)) is not None:
            _,u,k,packed = job
            src,*aliases = json.loads(packed)
            require((src[0],src[2])==(u,k),"Queue identity mismatch")
            arm = src[1]
            view = plan['questions'][u]['views'][arm]
            cell = requests[u][arm][str(k)]
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            row,text,ids = render(u,arm)
            req = request(text[k],row,view)
            key = fingerprint(req,ids)
            require(key==cell['hash'], f'Render drift {arm}/{u}/{k}')
            batch = verified_batch(proc,req,view,cell['tokens'],'cuda:0')
            aligned = align(probabilities(model,batch,ids),k)
            torch.cuda.synchronize()
            seconds = time.monotonic()-start
            rec = dict(uid=u,k=k,arm=arm,freeze=identity,request_sha256=key,aligned=aligned,
                gpu=card,seconds=seconds,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),visual_tokens=view['visual_tokens'],
                tokens=batch['input_ids'].shape[1],counts=view['counts'])
            store(run,rec)
            for dst in aliases:
                alias(run,identity,dst,src,rec,requests,plan)
            del req,batch
            print('Completed',u,k,arm,card,round(seconds,3),flush=True)

if __name__=='__main__':
    import sys
    from study import density_arg
    parser = density_arg()
    parser.add_argument('run')
    parser.add_argument('stage')
    parser.add_argument('card',type=int)
    args = parser.parse_args()
    main(args.run,args.stage,args.card,args.density)
