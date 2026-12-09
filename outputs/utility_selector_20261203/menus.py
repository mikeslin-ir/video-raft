"""Freeze train-only identities, folds and four-member menus without answer-bearing rows."""
from collections import Counter
import hashlib
import math
import random
from study import *
from features_u import Bank, alternatives, ro

def order(tag,value):
    return hashlib.sha256(f'U/42/{tag}/{value}'.encode()).hexdigest()

def census():
    db = ro(feature_paths('train')['refs'])
    options = dict(db.execute("select owner,count(*) from refs where split='train' and kind='option' group by owner"))
    db.close()
    rows = {}
    groups = read(SPLIT/'splits.json')['video_to_split']
    for r in indexed(SPLIT/'inputs/train-top32.jsonl',{v for v,s in groups.items() if s=='train'}):
        u,v = r['uid'],r['video_id']
        ids = [c['clip_id'] for c in r['candidates']]
        require([c['rank'] for c in r['candidates']]==list(range(1,len(ids)+1)) and len(ids)==len(set(ids)),'Retrieval rank mismatch')
        if len(ids)>=4:
            rows[u] = dict(video=v,n=options[u],ids=ids)
    return rows

def sample(rows):
    chosen,used,audit = [],set(),[]
    ranked = sorted(rows,key=lambda u:(len(rows[u]['ids'])<32,order('sample',u)))
    def take(u):
        used.add(rows[u]['video'])
        chosen.append(u)
    for sizes,quota in [((7,8),32),((5,),16),((6,),16)]:
        group = []
        for u in ranked:
            if rows[u]['n'] in sizes and rows[u]['video'] not in used:
                take(u)
                group.append(u)
                if len(group)==quota:
                    break
        require(len(group)==quota,'Insufficient audit videos')
        audit.extend(group)
    for u in ranked:
        if rows[u]['video'] not in used:
            take(u)
            if len(chosen)==256:
                break
    require(len(chosen)==256,'Insufficient pilot videos')
    pilot_videos = set(used)
    folds = {v:i%5 for i,v in enumerate(sorted(used,key=lambda v:order('fold',v)))}
    counts = Counter(used)
    available = set(rows)-set(chosen)
    expand = []
    tie = {u:order('expand',u) for u in available}
    for _ in range(744):
        u = min(available,key=lambda u:(counts[rows[u]['video']],len(rows[u]['ids'])<32,tie[u]))
        available.remove(u)
        expand.append(u)
        counts[rows[u]['video']]+=1
    new = sorted(counts.keys()-pilot_videos,key=lambda v:order('confirmation',v))
    require(new,'No expansion-only confirmation videos')
    return dict(seed=42,pilot=chosen,audit=audit,folds=folds,expand=expand,
                replace=sorted(expand,key=lambda u:order('replace',u))[:372],
                confirmation=new[:math.ceil(len(new)/5)])

def menu(u,r,scores,position):
    ids = r['ids']
    x = max(range(2,len(ids)),key=scores.__getitem__)
    bins = [[i for i in range(lo,min(hi,len(ids))) if i!=x] for lo,hi in [(2,8),(8,16),(16,32)]]
    target = position%3
    b = next((target+i)%3 for i in range(3) if bins[(target+i)%3])
    y = random.Random(order('Y',u)).choice(bins[b])
    members = dict(A=0,B=1,X=x,Y=y)
    return dict(video=r['video'],ids=ids,n=r['n'],short=len(ids)<32,members=members,
                stratum=b, pairs={a:sorted(members[k] for k in a) for a in ARMS})

def build(density):
    import torch
    cpu_only()
    torch.set_num_threads(1)
    rules()
    lock_feature_sources()
    rows = census()
    split = sample(rows)
    locked_json(ART/'population.json',split)
    bank = Bank('train')
    menus,coverage = {},Counter()
    for pos,u in enumerate(split['pilot']):
        r = rows[u]
        require(bank.ids(u)==r['ids'] and all(bank.catalog[c]['video']==r['video'] for c in r['ids']),'Candidate identity mismatch')
        f = bank.get(u)
        menus[u] = menu(u,r,alternatives(f),pos)
        coverage.update(questions=1,candidate_slots=len(r['ids']),frame_slots=int(f['valid'].sum()),missing_vectors=0)
    locked_json(ART/'pilot-menus.json',menus)
    locked_json(ART/'coverage.json',dict(coverage))
    print('Pilot frozen',dict(coverage),flush=True)
    return split,menus

if __name__=='__main__':
    build(density_arg().parse_args().density)
