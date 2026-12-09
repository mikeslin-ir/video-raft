"""Planning estimates calibrated to archived token counts and two-card SigLIP throughput."""
from paths import *
from collections import defaultdict
from render import CFG, shard
from candidates import TOP32

def estimate(plan):
    gold = indexed(SPLIT/'inputs/test-gold-V0.jsonl')
    nb = read(NB/'budget.json')['per_model']
    # The baseline token census includes text, both passes and short clips.
    cg_full = nb['test/top8']['gpu_h']
    cg_blind = nb['test/blind']['gpu_h']
    lv_full = CFG['lv_two_pass_cell_gpu_h']  # Frozen calibration from the accepted four-cell LV budget.
    modes = ('two_pass','one_pass','letter_only')
    stages = {key:dict.fromkeys(modes,0.) for key in (
        'LV queries and top32 (CPU)','LV SigLIP features','LV solver cells','CG clip sweep',
        'CG frame sweep','CG gold-clue sweep','analysis (CPU)')}
    feature_wall = 0.
    if any(c.bench=='lv' for c in plan):
        clips = {c['clip_id'] for r in rows(TOP32) for c in r['candidates']}
        frames = [0,0]
        for c in rows(LV/'evidence_pool.jsonl'):
            if c['clip_id'] in clips:
                frames[shard(c['video_id'])] += len(c['frame_files'])
        stages['LV SigLIP features'] = dict.fromkeys(modes,sum(frames)/95.4/3600)
        feature_wall = max(frames)/95.4/3600
    groups = defaultdict(list)
    for c in plan:
        if c.bench=='lv':
            stage, cost = 'LV solver cells',lv_full
        else:
            k = (sum(min(c.k,len(r['evidence'])) for r in gold.values())/len(gold) if c.clips=='gold' else c.k)
            # Allocate 1/8 of non-blind prefill to captions and 7/8 to images.
            cost = cg_blind+(cg_full-cg_blind)*(k/8)*(.125+.875*c.m/6)
            stage = 'CG gold-clue sweep' if c.frames=='clue' else 'CG frame sweep' if c.m<6 else 'CG clip sweep'
        groups[c.bench,c.model].append(cost)
        for mode in modes:
            stages[stage][mode] += cost if mode=='two_pass' else cost/2
    stages['total'] = {m:sum(v[m] for v in stages.values()) for m in modes}
    # launch.py alternates cells within each sequential benchmark/model group.
    solver_wall = sum(max(sum(costs[::2]),sum(costs[1::2])) for costs in groups.values())
    wall = {m:feature_wall + (solver_wall if m=='two_pass' else solver_wall/2) for m in modes}
    save(ART/'budget.json',dict(stages=stages,wall_hours_two_gpus=wall,cells=[c.name for c in plan],
         assumptions='Archived token-cost model. Each grammar or letter pass costs one prefill. '
                     'CG scales nonblind cost by clip count and 1/8 caption + 7/8 frame fraction. '
                     'SigLIP 95.4 images/s/card. Wall uses actual frame shards and alternating cell assignments. '
                     'Excludes startup, admission, CPU analysis and unmeasured top-N overhead.'))
    for stage,v in stages.items():
        print(stage,{m:round(v[m],2) for m in modes},'GPU-h')
    print('Two-GPU wall hours',{m:round(wall[m],2) for m in modes})
