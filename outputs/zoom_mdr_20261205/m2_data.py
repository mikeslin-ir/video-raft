"""Fit-only inputs, video cross-fitting, fixed presentations and length census."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import random
import sys

from context_z import ART, OUT, HERE, check, key, read, sha, signed, verified
from method import assignment, leaders, v4
from layouts import density, evidence, g2_pair, hybrid, reader
from smoke_data import selected_clips, selected_ranks
import numpy as np
import s7

BASE = OUT/'baseline_newsplit_20261126'
NB = BASE/'checkpoints/nb-s42/adapter'
GROUPS = ('G-clue','G-S1','G-distractor','G-replay')
PREP = ART/'m2prep'

@lru_cache(1)
def trainer():
    # Use exactly the study bindings used by baseline_newsplit/jobs.py.
    from context_z import module_file
    study = module_file('m2_nb_study',BASE/'study.py')
    options = module_file('m2_nb_options',study.PARENT/'options.py')
    bindings = {'study':study,'options':options}
    previous = {k:sys.modules.get(k) for k in bindings}
    sys.modules.update(bindings)
    try:
        import train_evidence
        return train_evidence
    finally:
        for name,module in previous.items():
            if module is None:
                sys.modules.pop(name,None)
            else:
                sys.modules[name] = module

def hashed(s):
    return hashlib.sha256(s.encode()).digest()

def fit_population():
    partition = read(v4.ROOT/'freeze.json')
    fit = set(partition['development']['questions'])
    videos = set(partition['development']['videos'])
    held = set(partition['holdout']['videos'])
    val = read(s7.BASE/'density_screen_20261203/split.json')
    with (s7.CG/'inputs/test-top32.jsonl').open('rb') as f:
        ids = [tuple(s.decode() for s in s7.HEADER.match(line).groups()) for line in f]
    test = {v for u,v in ids}
    check(len(ids)==922 and len(fit)==2940 and len(videos)==747 and len(held)==83,'Population counts')
    others = {'held':held,'open':set(val['screen']['videos']),'sealed':set(val['holdout']['videos']),
              'test':test}
    check(all(videos.isdisjoint(o) for o in others.values()),'Fit video overlap')
    with (s7.CG/'inputs/val-top32.jsonl').open('rb') as f:
        validation = {s7.HEADER.match(line)[1].decode() for line in f}
    check(len(validation)==461 and fit.isdisjoint(validation) and fit.isdisjoint(partition['holdout']['questions']) and fit.isdisjoint(u for u,v in ids)
          ,'Fit UID overlap')
    return fit,videos

def fit_data():
    fit,videos = fit_population()
    rows = {}
    with (s7.CG/'inputs/train-top8.jsonl').open('rb') as f:
        for line in f:
            uid,video = (s.decode() for s in s7.HEADER.match(line).groups())
            if uid in fit:
                check(video in videos and uid not in rows,'Invalid fit header')
                rows[uid] = json.loads(line)
    check(set(rows)==fit and {r['video_id'] for r in rows.values()}==videos,'Fit identity mismatch')
    ranks = selected_ranks('fit',rows)
    pools = {u:[c['clip_id'] for c in rank] for u,rank in ranks.items()}
    clips = selected_clips('fit',pools)
    for u,pool in pools.items():
        check(pool[:8]==[c['clip_id'] for c in rows[u]['evidence']] and
              all(clips[c]['video_id']==rows[u]['video_id'] for c in pool),'Clip identity')
    return rows,pools,clips

def extend(rows,pools):
    source = verified(ART/'s1.json')
    with np.load(s7.DB/'evidence-train.npz') as bank:
        ix = {u:i for i,u in enumerate(bank['uids'].tolist())}
        rel,cr,catalog = (bank[k] for k in ('rel','clip_rows','clip_ids'))
    oof = {}
    reproduced = 0
    for u,pool in pools.items():
        v = rows[u]['video_id']
        k = assignment(v)
        fold = source['folds'][k]
        check(fold['fold']==k and v not in fold['train_videos'],'OOF leakage')
        m,i,n = fold['model'],ix[u],len(pool)
        check(catalog[cr[i,:n]].tolist()==pool,'S1 candidate order')
        x = rel[i,:n].astype(float)
        z = (x-x.mean(0))/m['sd']
        scores = m['slope']*z[:,0]+z[:,1:]@m['weights']
        if u in source['oof']:
            check(leaders(scores)==leaders(source['oof'][u]),'Archived OOF pair drift '+u)
            reproduced += 1
            scores = source['oof'][u]
        oof[u] = list(scores)
    check(reproduced==1024 and len(oof)==2940,'OOF pair census')
    return dict(source_sha256=sha(ART/'s1.json'),reproduced=reproduced,scores=oof)

def manifest(rows,pools,oof):
    epochs,counts = [],[]
    for e in range(2):
        salt = f'm2t42/epoch{e}/'
        entries,stats = [],{g:Counter() for g in GROUPS}
        for j,u in enumerate(sorted(rows,key=lambda u:hashed(salt+u))):
            pool = pools[u]
            clues = set(rows[u]['gold_evidence_ids']).intersection(pool)
            gold = [i for i,c in enumerate(pool) if c in clues]
            group = GROUPS[j//735]
            ranks = sorted(leaders(oof[u]))
            if group=='G-clue' and gold:
                ranks = g2_pair(pool,gold)
            elif group=='G-distractor':
                candidates = [i for i,c in enumerate(pool) if c not in clues]
                check(len(candidates)>=2,'Too few distractors')
                ranks = sorted(sorted(candidates,key=lambda i:hashed(salt+u+'/'+pool[i]))[:2])
            elif group=='G-replay':
                ranks = []
            pair = [pool[i] for i in ranks]
            hits = len(clues.intersection(pair if ranks else pool[:8]))
            fallback = group=='G-clue' and not gold
            entries.append(dict(uid=u,epoch=e,group=group,pair=pair,in_pool_clues=len(gold),
                                displayed_hits=hits,fallback=fallback))
            stats[group].update(dict(total=1,with_clue=int(hits>0),fallback=int(fallback)))
        check(all(s['total']==735 for s in stats.values()),'Group size')
        epochs.append(sorted(entries,key=lambda x:hashed(salt+'order/'+x['uid'])))
        counts.append(stats)
    return dict(epochs=epochs,counts=counts,oof=key(oof))

def presentation(entry,data):
    rows,pools,clips = data
    u = entry['uid']
    row = rows[u]
    t = trainer()
    rng = random.Random(f"42/{entry['epoch']}/{u}")
    opts = list(range(len(row['options'])))
    rng.shuffle(opts)
    display = t.permute(row,opts)
    r8 = density.make_view(clips,pools[u][:8],'control')
    if entry['group']=='G-replay':
        items = row['evidence']
        # Use the actual nb-s42 export and original Qwen resize on replay.
        grids = []
        for c in items:
            block = []
            for p in c['frame_paths']:
                w,h = density.original(p)
                rh,rw = density.smart_resize(h,w,32,4096,131072)
                block.append([rw,rh])
            grids.append(block)
        blocks = [list(range(len(items)))]
    else:
        view = hybrid(clips,r8,entry['pair'])
        plan = dict(questions={u:dict(row=row,views={'M2-train':view})},clips=clips)
        items = evidence(plan,u,'M2-train')['evidence']
        g = iter(view['grids'])
        grids = [[next(g) for _ in c['frame_paths']] for c in items]
        blocks = [list(range(len(items)-2)),list(range(len(items)-2,len(items)))]
    for block in blocks:
        rng.shuffle(block)
    order = sum(blocks,[])
    view = dict(grids=[wh for i in order for wh in grids[i]])
    view['visual_tokens'] = density.tokens(view['grids'])
    if entry['group']!='G-replay':
        check(view['visual_tokens']<=r8['visual_tokens'],'R8 ceiling')
    display = dict(display,evidence=t.ordered([items[i] for i in order]))
    return display,view

@lru_cache(1)
def recipe():
    return trainer().recipe('nb-s42')

def example(entry,data,proc,encode=False,grids=None,frame_paths=None):
    import torch
    row,view = presentation(entry,data)
    if grids is not None:
        if encode:
            check(grids==view['grids'],'Frozen per-image grids changed')
        else:
            grids.extend(view['grids'])
    if frame_paths is not None:
        frame_paths.update(p for c in row['evidence'] for p in c['frame_paths'])
    record = trainer().records(row,recipe())
    msg = record['messages']
    prefix = proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    completed = proc.apply_chat_template(msg+[dict(role='assistant',content=record['target'])],
                        tokenize=False,add_generation_prompt=False,enable_thinking=False)
    tok = proc.tokenizer
    ids = tok(prefix,add_special_tokens=False).input_ids
    full = tok(completed,add_special_tokens=False).input_ids
    check(full[:len(ids)]==ids and ids.count(tok.convert_tokens_to_ids(proc.image_token))==len(view['grids']),
          'Target or image boundary')
    target = full[len(ids):]
    target = target[:target.index(tok.eos_token_id)+1]
    n = len(ids)+view['visual_tokens']-len(view['grids'])
    size = n+len(target)
    check(len(target)>1 and size<=recipe().max_length,'Context overflow')
    if not encode:
        return size
    b = density.verified_batch(proc,density.request(prefix,row,view),view,n,'cpu')
    b['input_ids'] = torch.cat((b['input_ids'],torch.tensor([target])),dim=1)
    b['attention_mask'] = torch.ones_like(b['input_ids'])
    for name in ('mm_token_type_ids','token_type_ids'):
        if name in b:
            b[name] = torch.nn.functional.pad(b[name],(0,len(target)))
    b['labels'] = b['input_ids'].clone()
    b['labels'][:,:n] = -100
    return b

def full_reference(data):
    """Reproduce the historical full-fit regression from fit-only clue annotations."""
    import torch
    import fit_clue
    from features_v4 import Engineered
    rows,pools,_ = data
    # Preserve the original fit reduction order. Only UID metadata is accessed
    # in the training selector archive.
    bank = torch.load(v4.TRAIN,map_location='cpu',weights_only=True,mmap=True)
    us = [u for u in bank['uids'] if u in rows]
    with np.load(s7.DB/'evidence-train.npz') as features:
        ix = {u:i for i,u in enumerate(features['uids'].tolist())}
        x = features['rel'][[ix[u] for u in us]].astype(float)
    engine = Engineered.__new__(Engineered)
    engine.index = {u:i for i,u in enumerate(us)}
    engine.x = x
    engine.valid = np.arange(x.shape[1])[None,:]<np.array([len(pools[u]) for u in us])[:,None]
    engine.gold = np.zeros_like(engine.valid)
    for i,u in enumerate(us):
        gold = set(rows[u]['gold_evidence_ids'])
        engine.gold[i,:len(pools[u])] = [c in gold for c in pools[u]]
    engine.centered = fit_clue.center(x,engine.valid)[0]
    model = json.loads(json.dumps(engine.fit(us)))
    check(model==verified(ART/'s1.json')['full'],'Full-fit S1 regression')
    return model

def coverage(data,plan,oof):
    rows,pools,_ = data
    census = Counter()
    for u,pool in pools.items():
        gold = set(rows[u]['gold_evidence_ids'])
        n = len(gold.intersection(pool))
        census['pool_'+str(min(n,2))] += 1
        census['top8_absent'] += not gold.intersection(pool[:8])
        census['oof_hit'] += any(pool[i] in gold for i in leaders(oof[u]))
        check(len(set(pool)-gold)>=2,'Insufficient distractors')
    groups = []
    for epoch in plan['epochs']:
        counts = {g:Counter() for g in GROUPS}
        for row in epoch:
            u = row['uid']
            gold = set(rows[u]['gold_evidence_ids'])
            wide = gold.intersection(pools[u][:8])
            dense = gold.intersection(row['pair'])
            check(row['displayed_hits']==len(wide if row['group']=='G-replay' else dense),'Manifest clue coverage')
            counts[row['group']].update(dict(total=1,dense_hit=int(bool(dense)),top8_hit=int(bool(wide)),
                                            any_displayed_hit=int(bool(wide|dense)),fallback=int(row['fallback'])))
        groups.append(counts)
    return dict(census=census,epochs=groups,manifest=sha(PREP/'manifest.json'))

def prepare():
    data = fit_data()
    signed(PREP/'full-reference.json',full_reference(data))
    oof = signed(PREP/'oof.json',extend(*data[:2]))
    plan = signed(PREP/'manifest.json',manifest(*data[:2],oof['scores']))
    signed(PREP/'coverage.json',coverage(data,plan,oof['scores']))
    proc = reader.processor()
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    lengths,grids,frames = [],[],set()
    for epoch in plan['epochs']:
        planned = {}
        lengths.append([example(x,data,proc,grids=planned.setdefault(x['uid'],[]),frame_paths=frames)
                        for x in epoch])
        grids.append(planned)
    signed(PREP/'grids.json',grids)
    paths = sorted(map(Path,frames))
    with ThreadPoolExecutor(8) as pool:
        signed(PREP/'source-jpegs.json',dict(zip(map(str,paths),pool.map(sha,paths),strict=True)))
    flat = sum(lengths,[])
    return signed(PREP/'lengths.json',dict(lengths=lengths,mean=np.mean(flat),maximum=max(flat),
                  truncated=0,count=len(flat),manifest=sha(PREP/'manifest.json')))

if __name__=='__main__':
    result = prepare()
    print({k:v for k,v in result.items() if k!='lengths'})
