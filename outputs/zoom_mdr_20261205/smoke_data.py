"""Deterministic smoke cohorts from public identities and option counts."""
import json
import numpy as np
import s7
from context_z import ART, HERE, check, key, read, verified
from method import hashed, v4
from populations import cg_bank
from inventory import render_clip

def cohorts():
    chosen = {}
    for stage in ('fit','held','test'):
        split = 'test' if stage=='test' else 'train'
        with np.load(v4.EVIDENCE/f'evidence-{split}.npz') as bank:
            counts = dict(zip(bank['uids'].tolist(),bank['nopts'].tolist(),strict=True))
        if stage=='fit':
            us = sorted(verified(ART/'s1.json')['subset'],key=hashed)[:8]
        else:
            pool = read(v4.ROOT/'freeze.json')['holdout']['questions'] if stage=='held' else counts
            us = sorted(pool,key=lambda u:(counts[u]!=5,hashed(u)))[:2]
        chosen[stage] = {u:counts[u] for u in us}
    with (s7.LV/'top32.jsonl').open() as f:
        us = sorted((json.loads(line)['uid'] for line in f),key=hashed)[:2]
    chosen['lvbench'] = dict.fromkeys(us,4)
    return chosen

def selected_ranks(stage,rows):
    path = s7.LV/'top32.jsonl' if stage=='lvbench' else s7.CG/'inputs'/(
        'test-top32.jsonl' if stage=='test' else 'train-top32.jsonl')
    ranks = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            u = r['uid']
            if u in rows:
                rank = r['candidates']
                check(u not in ranks and r['video_id']==rows[u]['video_id'] and
                      [c['rank'] for c in rank]==list(range(1,len(rank)+1)) and
                      2<=len({c['clip_id'] for c in rank})==len(rank)<=32,'Smoke rank join '+u)
                ranks[u] = rank
    check(rows.keys()==ranks.keys(),'Missing smoke ranks')
    return ranks

def selected_clips(stage,ids):
    needed = {c for pool in ids.values() for c in pool}
    if stage in ('fit','held'):
        catalog = read(v4.B/'catalog.json')
        return {c:render_clip(catalog[c]) for c in needed}
    path = s7.OUT/('lvbench' if stage=='lvbench' else 'cgbench')/'simple_frames/evidence_pool.jsonl'
    clips = {}
    with path.open('rb') as f:
        for line in f:
            cid = line.split(b'"',4)[3].decode()
            if cid in needed:
                r = json.loads(line)
                clips[cid] = {k:r[k] for k in ('clip_id','video_id','start_time','end_time','timestamp',
                                                'caption','frame_files','source_id') if k in r}
    check(clips.keys()==needed,'Missing smoke clips')
    return clips

def sample_rows(stage,counts):
    from gates import smoke_public
    if stage=='fit':
        rows = {}
        with (s7.CG/'inputs/train-top8.jsonl').open('rb') as stream:
            for line in stream:
                if s7.HEADER.match(line)[1].decode() in counts:
                    row = json.loads(line)
                    rows[row['uid']] = row
    else:
        rows = smoke_public(stage,counts)
    check({u:len(r['options']) for u,r in rows.items()}==counts,'Smoke option-count drift')
    return rows

def data_for(stage,counts,cards):
    rows = sample_rows(stage,counts)
    pins = verified(HERE/'registration.json')['smoke_row_hashes']
    check(key(rows)==pins[stage],'Smoke input changed for '+stage)
    ranks = selected_ranks(stage,rows)
    ids = {u:[r['clip_id'] for r in rank] for u,rank in ranks.items()}
    clips = selected_clips(stage,ids)
    check(all(clips[c]['video_id']==rows[u]['video_id'] for u,pool in ids.items() for c in pool),
          'Smoke cross-video join')
    if stage=='lvbench':
        from transfer import smoke_lv_bank
        bank = smoke_lv_bank(rows,ranks,clips,cards)
    else:
        bank = cg_bank('test' if stage=='test' else 'train',rows,ids)
    model = verified(ART/'s1.json')
    from populations import s1_scores
    scores = s1_scores(bank,model,stage=='fit')
    clues = {u:[i for i,c in enumerate(ids[u]) if c in row['gold_evidence_ids']]
             for u,row in rows.items()} if stage=='fit' else {}
    return dict(rows=rows,ids=ids,clips=clips,bank=bank,s1=scores,clues=clues)

def lv_work_counts(counts):
    from gates import prediction_only,smoke_public
    from transfer import adapters
    with prediction_only():
        rows = smoke_public('lvbench',counts)
        ranks = selected_ranks('lvbench',rows)
        clips = selected_clips('lvbench',{u:[r['clip_id'] for r in rank] for u,rank in ranks.items()})
        f = adapters()
        needed = f.required_texts(*f.texts(rows,clips))
        return {name:sum(tuple(v) in keys for v in read(s7.ART/'features'/(name+'-todo.json')))
                for name,keys in needed.items()}
