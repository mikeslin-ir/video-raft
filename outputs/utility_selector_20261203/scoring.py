"""Deduplicate by rendered bytes including across shifts. Restore alignment per alias."""
from collections import defaultdict
import math
from statistics import mean
from study import *
import records
from dispatch import verified, queue, claim
from stage0_vendor.options import rotation
from hf import align

def alias(run,identity,dst,src,rec,requests,plan):
    u,arm,k = dst
    cell = requests[u][arm][str(k)]
    view = plan['questions'][u]['views'][arm]
    require(cell==dict(hash=rec['request_sha256'],tokens=rec['tokens']),'Alias hash/length mismatch')
    values = rec['aligned']
    displayed = [values[i] for i in rotation(len(values),src[2])]
    records.store(run,dict(uid=u,k=k,arm=arm,freeze=identity,request_sha256=cell['hash'],
        aligned=align(displayed,k),tokens=cell['tokens'],visual_tokens=view['visual_tokens'],
        counts=view['counts'],reused=list(src)))

def jobs_for(run,identity,plan,requests):
    groups = defaultdict(list)
    for u,actions in requests.items():
        for arm,cells in actions.items():
            for k,cell in cells.items():
                groups[cell['hash']].append((u,arm,int(k)))
    jobs = []
    for group in groups.values():
        found = None
        missing = []
        for u,a,k in group:
            if records.path(run,a,u,k).is_file():
                found = (u,a,k),verified(run,identity,u,k,a,plan,requests)
            else:
                missing.append((u,a,k))
        if found:
            for dest in missing:
                alias(run,identity,dest,*found,requests,plan)
        elif missing:
            u,a,k = missing[0]
            jobs.append(dict(uid=u,k=k,arms=missing,cost=700+requests[u][a][str(k)]['tokens']))
    return jobs

def teacher(row,cells,expected):
    labels = sorted(row['options'])
    require([c['k'] for c in cells]==expected and len(set(expected))==len(expected)>0,'Incomplete teacher rotation')
    means = [mean(v) for v in zip(*(c['aligned'] for c in cells),strict=True)]
    require(len(means)==len(labels) and all(map(math.isfinite,means)),'Invalid teacher')
    win = max(range(len(labels)),key=means.__getitem__)
    g = labels.index(row['answer'])
    z = means[win]+math.log(sum(math.exp(x-means[win]) for x in means))
    return dict(logp=[x-z for x in means],gold_logp=means[g]-z,correct=int(win==g),
                margin=means[g]-max(means[:g]+means[g+1:]))

def collect(density,stage,run,identity,plan,requests):
    from plans import schedule_shifts
    if stage=='val4':
        selector_freeze(density,'final')
    labels = {}
    for u,q in plan['questions'].items():
        scores = {}
        for a,view in q['views'].items():
            ks = schedule_shifts(stage,len(q['row']['options']),a)
            cells = [verified(run,identity,u,k,a,plan,requests) for k in ks]
            scores[a] = dict(**teacher(q['row'],cells,ks),pair=q['pairs'][a],counts=view['counts'],
                visual=view['visual_tokens'],total=mean(c['tokens'] for c in cells),
                seconds=[c['seconds'] for c in cells if 'seconds' in c])
        labels[u] = dict(video=q['row']['video_id'],ids=q['ids'],scores=scores)
    def write(name,group):
        locked_json(run/(name+'.json'),dict(freeze=identity,density=density,questions=group,sha256=object_hash(group)))
    if stage=='expand':
        held = set(read(ART/'population.json')['confirmation'])
        write('confirmation',{u:r for u,r in labels.items() if r['video'] in held})
        labels = {u:r for u,r in labels.items() if r['video'] not in held}
    write('labels',labels)

def load_labels(density,stage,name='labels'):
    from plans import holdout
    if stage=='val4':
        selector_freeze(density,'final')
    rules()
    run = run_dir(density,stage)
    receipt = read(run/'freeze.json')
    require((receipt['stage'],receipt['density'])==(stage,density),'Wrong scoring freeze')
    menu_path = run/'menu.json'
    require(str(menu_path) in receipt['files'],'Missing scored menu pin')
    identity = verify_files(receipt)
    data = read(run/(name+'.json'))
    require(data['density']==density and data['freeze']==identity,'Label provenance mismatch')
    rows = data['questions']
    require(object_hash(rows)==data['sha256'],'Label content digest mismatch')
    if stage=='val4':
        allowed = holdout()
    else:
        pop = read(ART/'population.json')
        train = dict(indexed(SPLIT/'train.jsonl'))
        held = set(pop['confirmation'])
        allowed = {u:train[u] for u in pop[stage] if stage!='expand' or (train[u] in held)==(name=='confirmation')}
    require({u:r['video'] for u,r in rows.items()}==allowed,'Wrong label partition')
    menu = read(menu_path)
    for u,row in rows.items():
        require(row['ids']==menu[u]['ids'],f'Label candidate order differs from scored menu for {u}')
    return rows
