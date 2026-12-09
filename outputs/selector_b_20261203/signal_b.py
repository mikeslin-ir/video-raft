"""S3 action generation, independent-shift protocol, and fixed reward scale."""
from itertools import combinations
from statistics import median,mean
import torch
from paths_b import *
from selector import distribution,greedy,draw
from reader_plan import rotation_set

ARMS=['draw0','draw1','draw2','draw3','greedy']

def calibrate(logits):
    candidates=[]
    # Pools are ragged. Each question has unit weight in both diagnostics.
    for i in range(-80,81):
        t=2**(i/8)
        overlap,unique=[],[]
        for z in logits.values():
            _,_,lm,q=distribution(z,t)
            pair=greedy(z,torch.arange(len(z)))
            overlap.append(q[pair].sum().item())
            unique.append((-torch.expm1(4*torch.log1p(-lm.exp().clamp(max=1)))).sum().item())
        o,d=mean(overlap),mean(unique)
        if d>=3:
            candidates.append((abs(o-1),t,o,d))
    require(bool(candidates),'Diversity target infeasible')
    gap,t,o,d=min(candidates)
    require(.85 <= o <= 1.15,'Overlap outside registered tolerance')
    return dict(T=t,expected_overlap=o,expected_distinct=d)

def make_draws(logits):
    cal=calibrate(logits)
    rng=torch.Generator().manual_seed(42)
    menus={}
    for u,z in sorted(logits.items()):
        draws=draw(z,cal['T'],4,rng).tolist()
        menus[u]=dict(zip(ARMS,draws+[sorted(greedy(z,torch.arange(len(z))).tolist())],strict=True))
    return cal,menus

def prepare_signal():
    from train_b import Bank,canonical,load_model,frozen_picks
    frozen_picks()
    source=read(ART/'open/decision.json')
    require(source['picks']==sha(ART/'s2/picks-freeze.json') and source['registration']==sha(ART/'freeze.json')
            and source['reader']==sha(ART/'open/freeze.json'),'S2 decision lineage')
    bank=Bank('train')
    name=source['selected']
    model=load_model(name,'cpu')
    with torch.inference_mode():
        logits={u:canonical(model,bank,u,'deployment','cpu') for u in read(ART/'allocation.json')['s3']}
    cal,menus=make_draws(logits)
    locked_json(ART/'signal/policy.json',dict(checkpoint=name,weights=sha(ART/'s2'/(name+'.pt')),
                decision=sha(ART/'open/decision.json'),logits={u:z.tolist() for u,z in logits.items()},**cal))
    locked_json(ART/'signal/menu.json',menus)
    return menus

def contrasts(scores,train):
    choices={}
    for u in sorted(scores,key=lambda u:order('audit-video',u)):
        if len(rotation_set('audit',train[u]['n']))<2:
            continue
        pairs=[]
        for a,b in combinations(ARMS,2):
            gap=scores[u][a]['gold_logp']-scores[u][b]['gold_logp']
            if abs(gap)>.11:
                pairs.append((order('audit-contrast',f'{u}/{a}/{b}'),a,b,gap))
        if pairs:
            _,a,b,gap=min(pairs)
            choices[u]=dict(arms=[a,b],main_gap=gap,video=train[u]['video'])
        if len(choices)==32:
            break
    require(len({c['video'] for c in choices.values()})==len(choices),'Audit video multiplicity')
    return choices

def signal_metrics(scores,choices,audit):
    ranges={}
    for u,row in scores.items():
        vals=[row[a]['gold_logp'] for a in ARMS[:4]]
        ranges[u]=dict(draw_range=max(vals)-min(vals),rewards=vals,greedy=row['greedy']['gold_logp'],
                       mixed=len({row[a]['correct'] for a in ARMS[:4]})>1,
                       best_gain=max(vals)-row['greedy']['gold_logp'])
    require(audit.keys()==choices.keys(),'Audit population mismatch')
    agreement={}
    for u,c in choices.items():
        a,b=c['arms']
        gap=audit[u][a]['gold_logp']-audit[u][b]['gold_logp']
        agreement[u]=dict(main_gap=c['main_gap'],audit_gap=gap,agree=gap*c['main_gap']>0)
    counts=dict(spread=sum(v['draw_range']>.11 for v in ranges.values()),mixed=sum(v['mixed'] for v in ranges.values()),
                beats_greedy=sum(v['best_gain']>.11 for v in ranges.values()),audit_n=len(choices),
                agree=sum(x['agree'] for x in agreement.values()))
    ok=(counts['spread']>=55 and counts['mixed']>=15 and counts['beats_greedy']>=15 and
        counts['audit_n']>=20 and 5*counts['agree']>=4*counts['audit_n'])
    return dict(ranges=ranges,s=max(.25,median(v['draw_range'] for v in ranges.values())),audit=agreement,
                counts=counts,decision='PASS' if ok else 'STOP')
