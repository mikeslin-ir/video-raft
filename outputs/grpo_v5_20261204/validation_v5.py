"""Registered validation populations, frozen feature joins and greedy reader plans."""
from functools import lru_cache
import json
import mmap
import numpy as np
import torch
from v5_common import (Engineered, FullBank, check, features, pinned_s7, s7, split,
                       train_features, v4, sha, read)


@lru_cache(None)
def reference(name):
    if name == 'sealed':
        return pinned_s7('manifest.json',name)
    path = s7.S1/'manifest.json'
    freeze = v4.old.pinned(s7.S1/'freeze.json')
    check(sha(path)==freeze['launch_files'][str(path)], 'Stage1 manifest changed')
    return read(path)


@lru_cache(1)
def population():
    dev, held, rows = split()
    groups = {name:{u:q['row']['video_id'] for u,q in reference(name)['questions'].items()}
              for name in ('open','sealed')}
    groups['held'] = {u:rows[u]['video'] for u in held}
    check([len(g) for g in groups.values()]==[231,230,289], 'Validation counts')
    uids = set().union(*groups.values())
    videos = [set(g.values()) for g in groups.values()]
    check(len(uids)==750 and uids.isdisjoint(dev) and len(set.union(*videos))==sum(map(len,videos))==202
          and set.union(*videos).isdisjoint(rows[u]['video'] for u in dev), 'Validation overlap')
    return groups


@lru_cache(None)
def data(name):
    rows,ranks,clips = s7.sources(name)
    check({u:r['video_id'] for u,r in rows.items()}==population()[name], 'Validation source drift')
    for u,q in reference(name)['questions'].items():
        check(all(q['row'][k]==v for k,v in rows[u].items()), 'Validation question drift '+u)
    return rows,ranks,clips


@lru_cache(1)
def open_engineered():
    eng = Engineered('open')
    eng.apply(train_features()[1])
    return eng


@lru_cache(1)
def open_bank():
    return FullBank('open')


@lru_cache(None)
def prior_scores(name):
    if name in ('held','open'):
        eng = train_features()[0] if name=='held' else open_engineered()
        return {u:eng.scores[eng.index[u],:len(eng.rows[u]['ids'])] for u in population()[name]}
    from cg_features_v5 import test_matrix
    from fit_clue import center
    rows,ranks,_ = data(name)
    rel,valid = test_matrix(rows,ranks,name)
    fit = train_features()[1]
    x = center(rel.astype(float),valid)[0]/fit['sd']
    scores = fit['slope']*x[:,:,0]+x[:,:,1:]@fit['weights']
    return {u:scores[i,valid[i]] for i,u in enumerate(sorted(rows))}


@torch.no_grad()
def plan_for(name, epoch, model, cards):
    from reader_v5 import train_render, density
    from cg_features_v5 import TestBank
    pop = population()[name]
    if epoch == 0:
        menus = {u:dict(v5=sorted(np.argsort(-s,kind='stable')[:2].tolist()))
                 for u,s in prior_scores(name).items()}
    else:
        if name == 'open':
            eng = open_engineered()
            def inputs(u):
                f = open_bank().full(u,'v5','cpu',eng)
                f.update(s1=torch.from_numpy(eng.scores[eng.index[u],f['rank'].numpy()]),scale=eng.a)
                return f
        elif name == 'sealed':
            inputs = TestBank(*data(name),train_features()[1],cards,stage=name).features
        else:
            inputs = features
        menus = {}
        for u in pop:
            z,_,pairs = model(inputs(u))
            menus[u] = dict(v5=pairs[z.argmax()].tolist())
    if name == 'held':
        plan = train_render(menus,held=True)
    else:
        rows,ranks,clips = data(name)
        questions,used = {},set()
        for u,item in menus.items():
            ids = [ranks[u][j]['clip_id'] for j in item['v5']]
            if name=='open':
                check([r['clip_id'] for r in ranks[u]]==open_engineered().rows[u]['ids'],'Open rank drift')
            ceiling = reference(name)['questions'][u]['views']['R8']['visual_tokens']
            view = density.make_view(clips,ids,'mixed',ceiling)
            questions[u] = dict(row=rows[u],views=dict(v5=view))
            used.update(ids)
        plan = dict(questions=questions, clips={c:clips[c] for c in sorted(used)})
    shifts = {u:v4.shifts(len(q['row']['options'])) for u,q in plan['questions'].items()}
    return plan,shifts


@lru_cache(None)
def cg_answers(name):
    rows = data(name)[0]
    answers = {}
    with s7.qpath(name).open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as raw:
        pos = 0
        while pos < len(raw):
            header = s7.HEADER.match(raw,pos)
            check(header, 'Invalid validation identity prefix')
            u = header[1].decode()
            end = raw.find(b'\n',header.end())
            end = len(raw) if end<0 else end
            if u in rows:
                row = json.loads(raw[pos:end])
                check(u not in answers and all(row[k]==rows[u][k] for k in ('video_id','question','options'))
                      and row['answer'] in rows[u]['options'], 'Validation label join')
                answers[u] = row['answer']
            pos = end+1
    check(answers.keys()==rows.keys(), 'Missing validation labels')
    return answers


def gold_index(name,u,row):
    answer = row['answer'] if name=='held' else cg_answers(name)[u]
    return sorted(row['options']).index(answer)
