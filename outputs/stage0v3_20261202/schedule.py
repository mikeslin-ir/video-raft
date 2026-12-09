"""Construct the paired study schedule and balance estimated remaining prefill work."""
from functools import lru_cache
from protocol import (ART, CFG, RULES, R1, R2, HIGH, read, view, shifts, require)
from records import path,load

@lru_cache(maxsize=None)
def image_tokens(filename,cap):
    from qwen_vl_utils.vision_process import smart_resize
    from PIL import Image
    with Image.open(filename) as im:
        width,height = im.size
    h,w = smart_resize(height,width,32,4096,cap)
    return h*w//1024

def full_lengths(full):
    from transformers import AutoProcessor
    from stage0_vendor import common
    from stage0_vendor.rotation import shifted
    cfg = read(CFG)
    proc = AutoProcessor.from_pretrained(cfg['adapter'],local_files_only=True)
    result = {}
    for u,r in full.items():
        # One placeholder already exists per JPEG in the original tokenization.
        visual_extra = sum(image_tokens(p,131072)-1 for c in r['evidence'] for p in c['frame_paths'])
        messages = common.build(r,cfg)[0]
        lengths = []
        for k in shifts(len(r['options'])):
            from stage0_vendor.utils.prompting import simple_question_header
            messages[-1]['content'][0]['text'] = simple_question_header(shifted(r,k))
            lengths.append(len(proc.tokenizer(common.render(proc,messages)+'Answer:').input_ids)+visual_extra)
        result[u] = max(lengths)
    return result

def longest_full_rows():
    lengths = read(ART/'full-lengths.json')
    return sorted(lengths,key=lambda u:(-lengths[u],u))[:3]

def schedule(stage,full,gold,plan,high=False):
    if stage=='timing':
        longest = longest_full_rows()
        # Pilot near-ties with HF/vLLM flips, frozen before v3 scores.
        parity = ['1897','10925','10505']
        base = list(dict.fromkeys(longest+parity))
        arms = {'FULL':base,'BLIND':base,'CLEAR-off':parity,'CLEAR':base}
        def clip_size(u):
            c = full[u]['evidence'][plan[u]['star']-1]
            return len(c['frame_paths']),len(c['caption']),u
        short = sorted((u for u in full if plan[u]['star']),key=clip_size)[:6]
        for arm in R1[2:]:
            arms[arm] = short
        # Include typical/gold extremes and only feasible, changed substitutions.
        picked = sorted((u for u in full if plan[u]['sham']),key=lambda u:(len(gold[u]['evidence']),u))
        sample = picked[:2]+picked[len(picked)//2:len(picked)//2+2]+picked[-2:]
        for arm in ['GOLD','REPLACE-GOLD','SHAM-REPLACE']+(HIGH if high else []):
            arms[arm] = sample
        return {u:[a for a,group in arms.items() if u in group] for u in full if any(u in g for g in arms.values())}
    require(stage in ('round1','round2'), 'Unknown stage')
    arms = R1 if stage=='round1' else R2+(HIGH if high else [])
    result = {u:[a for a in arms if view(a,u,full,gold,plan) is not None] for u in full}
    if stage=='round2':
        for u in ('1897','10925','10505'):
            result[u].insert(result[u].index('CLEAR'),'CLEAR-off')
    return result

def balance(run,identity,sched,full,gold,plan):
    costs = {}
    for u,arms in sched.items():
        n = len(full[u]['options'])
        for arm in arms:
            remaining = 0
            for k in shifts(n):
                if path(run,arm,u,k).exists():
                    load(run,identity,arm,u,k,n)
                else:
                    remaining += 1
            if not remaining:
                continue
            r = view(arm,u,full,gold,plan)
            visual = sum(image_tokens(p,262144 if arm in HIGH else 131072) for c in r['evidence'] for p in c['frame_paths'])
            text = (len(r['question'])+sum(map(len,r['options'].values()))+sum(len(c['caption']) for c in r['evidence']))/4
            # Fixed render/forward overhead plus text, actual image grids and shifted probes.
            cost = 700+text+visual
            if arm.startswith('CLEAR'):
                cost = 2.5*cost+1.5*(700+text)
            costs[u] = costs.get(u,0)+remaining*cost
    loads = {2:0.,3:0.}
    jobs = []
    for u in sorted(costs,key=lambda u:(-costs[u],u)):
        card = min(loads,key=loads.get)
        loads[card] += costs[u]
        jobs.append((u,costs[u],card))
    return jobs
