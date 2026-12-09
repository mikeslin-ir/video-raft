from context_z import ART, check, read, key
from method import prepare_s1, population, hashed
from v5_common import v4, s7, s7_freeze
from fit_clue import selected_rows
from inventory import render_clip
import numpy as np
import json

def cg_bank(split,rows,ids):
    path = v4.EVIDENCE/f'evidence-{split}.npz'
    with np.load(path,allow_pickle=False) as bank:
        lookup = {u:i for i,u in enumerate(bank['uids'].tolist())}
        catalog = bank['clip_ids']
    us = list(rows)
    ix = [lookup[u] for u in us]
    rel,option,nc,no,cr = [selected_rows(path,k,ix) for k in ('rel','option','nclips','nopts','clip_rows')]
    for i,u in enumerate(us):
        check(nc[i]==len(ids[u]) and no[i]==len(rows[u]['options']) and
              ids[u]==catalog[cr[i,:nc[i]]].tolist(), 'Feature join '+u)
    return {u:(rel[i,:nc[i]], option[i,:nc[i],:no[i]]) for i,u in enumerate(us)}

def train_source(stage):
    subset,held,meta = population()
    use = set(held if stage=='held' else sorted(subset,key=hashed)[:8] if stage=='smoke' else subset)
    rows = {}
    with (v4.SPLIT/'inputs/train-top8.jsonl').open('rb') as stream:
        for line in stream:
            if s7.HEADER.match(line)[1].decode() in use:
                r = json.loads(line)
                rows[r['uid']] = r
    check(rows.keys()==use, 'Fit/held population mismatch')
    ids = {u:meta[u]['ids'] for u in rows}
    catalog = read(v4.B/'catalog.json')
    clips = {c:render_clip(catalog[c]) for c in {c for pool in ids.values() for c in pool}}
    for u,row in rows.items():
        check(row['video_id']==meta[u]['video'] and [c['clip_id'] for c in row['evidence']]==ids[u][:8],
              'Train retrieval join')
    return rows,ids,clips,{u:meta[u]['gold'] for u in rows}

def open_clue_ranks(ids=None):
    # The registered G2 probe uses clip annotations. The feature table contains
    # the ranked pool and its clue mask, independent of the correct answer.
    with np.load(s7.S1/'open-features.npz') as b:
        clues = {}
        for u,pool,mask in zip(b['uids'].tolist(),b['ids'].tolist(),b['gold'],strict=True):
            if ids is not None:
                check(ids[u]==[c for c in pool if c],'Open rank join')
            clues[u] = np.flatnonzero(mask).tolist()
    return clues

def load(stage,cards=()):
    model = prepare_s1()
    if stage in ('smoke','fit','held'):
        rows,ids,clips,clues = train_source(stage)
        bank = cg_bank('train',rows,ids)
    else:
        if stage in ('test','lvbench'):
            from gates import authorize
            authorize(stage)
        from contextlib import nullcontext
        from gates import input_access
        with (input_access(stage,'public') if stage in ('test','lvbench') else nullcontext()):
            rows,ranks,clips = s7.sources(stage)
        check(key(sorted(rows))==s7_freeze()['uid_hashes'][stage] if stage!='open' else len(rows)==231,
              'Evaluation population')
        ids = {u:[c['clip_id'] for c in rank] for u,rank in ranks.items()}
        clues = {}
        if stage=='open':
            clues = open_clue_ranks(ids)
            check(clues.keys()==rows.keys(), 'Open clue coverage')
        if stage=='lvbench':
            from transfer import lv_bank
            bank = lv_bank(rows,ranks,clips,cards)
        else:
            bank = cg_bank('val' if stage=='open' else 'test',rows,ids)
    scores = s1_scores(bank,model,stage in ('fit','smoke'))
    return dict(rows=rows,ids=ids,clips=clips,clues=clues,s1=scores,bank=bank)

def s1_scores(bank,model,oof):
    scores = {}
    for u,(rel,_) in bank.items():
        if oof:
            scores[u] = model['oof'][u]
        else:
            m = model['full']
            x = rel.astype(float)
            z = (x-x.mean(0))/m['sd']
            scores[u] = m['slope']*z[:,0]+z[:,1:]@m['weights']
    return scores
