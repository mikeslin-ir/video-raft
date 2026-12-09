"""Build distinct, scored menus from D4 Part 1 and the two E2 training chains."""
from collections import Counter, defaultdict
import gzip
import json
import numpy as np
from paths import ANCHOR, D4, E2, SPLIT, read, sha
from vendored_pilot import outcome, two

def packed(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)

def rows(split, data):
    with (SPLIT/'inputs'/f'{split}-top32.jsonl').open() as f:
        raw = {r['uid']:r for r in map(json.loads,f)}
    ix = {u:i for i,u in enumerate(data.uids)}
    assert raw.keys() == ix.keys()
    for u,r in raw.items():
        ids = [c['clip_id'] for c in r['candidates']]
        assert tuple(ids) == data.ids[ix[u]]
        assert [c['rank'] for c in r['candidates']] == list(range(1,len(ids)+1))
    return {u:r['video_id'] for u,r in raw.items()}, ix

def store():
    return defaultdict(lambda:defaultdict(list))

def append(records, uid, ranks, c, l):
    key = tuple(ranks)
    assert key == tuple(sorted(set(key))) and len(key)==8 and 0 <= key[0] <= key[-1] < 32
    assert c in (0,1) and np.isfinite(l) and l <= 1e-9
    records[uid][key].append((int(c),l))

def summaries(records):
    sizes = [len(m) for m in records.values()]
    certain, graded, confidence, mixed = 0,0,0,0
    repeats = conf_c = conf_l = 0
    for menu in records.values():
        vals = np.array([np.mean(a,axis=0) for a in menu.values()])
        c,l = vals.T
        mixed += int(c.max()==1 and c.min()==0)
        certain += int((c==1).sum()*(c==0).sum())
        graded += int((c[:,None]>c).sum())
        confidence += int(((c[:,None]==c)&(l[:,None]-l>.11)).sum())
        for a in menu.values():
            repeats += len(a)-1
            conf_c += len({v[0] for v in a})>1
            conf_l += len({v[1] for v in a})>1
    return dict(questions=len(sizes),sets=sum(sizes),sets_min=min(sizes),sets_max=max(sizes),
                sets_mean=float(np.mean(sizes)),sets_hist=dict(sorted(Counter(sizes).items())),
                mixed=mixed,pure_correct_pairs=certain,correct_pairs=graded,confidence_pairs=confidence,
                anchors=sum(ANCHOR in m for m in records.values()),repeated_scores=repeats,
                correctness_conflicts=conf_c,logp_conflicts=conf_l)

def d4_data(data,ix):
    groups=packed(D4/'prep/groups.json.gz')
    packs=packed(D4/'prep/train-rows.json.gz')
    selected={i:g for i,g in enumerate(groups) if g['part']==1 and g['k']==8}
    assert len(selected)==320 and sum(g['full'] for g in selected.values())==80
    records=store()
    seen=set()
    for p in sorted((D4/'chain/journals').glob('p1-*.json')):
        for i,name,rec in read(p)['scores']:
            if i not in selected:
                continue
            g=selected[i]
            u=g['uid']
            pk=packs[u]
            assert tuple(pk['ids'])==data.ids[ix[u]] and pk['row']['answer']==rec['gold']
            assert (i,name) not in seen
            seen.add((i,name))
            ranks=g['sets'][name]['ranks']
            append(records,u,ranks,*outcome(rec,two(len(pk['row']['options']))))
    assert all(len(g['draws'])==17 and set(g['sets'])=={d['set'] for d in g['draws']} for g in selected.values())
    assert seen=={(i,k) for i,g in selected.items() for k in g['sets']}
    return records

def e2_data(data,ix):
    ident=read(E2/'prep/chain/ready.json')['identity']
    packs=packed(E2/'prep/chain/train.json.gz')
    assert all(tuple(packs[u]['ids'])==data.ids[ix[u]] for u in ident['train'])
    arms={}
    for arm in ('A','B'):
        records=store()
        root=E2/'runs'/arm/'chain'
        assert read(root/'identity.json')['reward_mode']=='real'
        order=[]
        for s in range(1,41):
            name=f'step-{s:03}.json'
            r=read(root/'rollouts'/name)
            step=read(root/'steps'/name)
            order.extend(r['uids'])
            seen={}
            for u,sets,idx,cs,rs in zip(r['uids'],r['sets'],r['multiplicity_map'],step['correct'],step['rewards'],strict=True):
                assert len(sets)==len(idx)==len(cs)==len(rs)==8
                for ranks,j,c,reward in zip(sets,idx,cs,rs,strict=True):
                    task=r['tasks'][j]
                    assert task==dict(split='train',uid=u,ranks=ranks,order=ident['orders'][u],
                                      ks=two(len(packs[u]['row']['options'])))
                    if j in seen:
                        assert seen[j]==(c,reward)
                        continue
                    seen[j]=(c,reward)
                    append(records,u,ranks,c,2*(reward-c))
            assert set(seen)==set(range(len(r['tasks'])))
        assert order==ident['train'] and len(set(order))==1280
        arms[arm]=records
    return arms

def merge(*sources):
    combined=store()
    for source in sources:
        for u,menu in source.items():
            for k,vals in menu.items():
                combined[u][k].extend(vals)
    return combined

def train_logs(data):
    videos,ix=rows('train',data)
    pilot=d4_data(data,ix)
    arms=e2_data(data,ix)
    e2=merge(*arms.values())
    combined=merge(pilot,e2)
    counts={n:summaries(r) for n,r in [('D4',pilot),*arms.items(),('A+B',e2),('merged',combined)]}
    assert counts['A']['mixed']==265 and counts['B']['mixed']==262
    counts['overlapping_uids']=len(pilot.keys() & e2.keys())
    counts['videos']=len({videos[u] for u in combined})
    return combined, videos,ix,counts
