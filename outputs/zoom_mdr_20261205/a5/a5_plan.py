"""Construct the three A5 views from the committed LVBench feature bank."""
from itertools import combinations
from pathlib import Path
from a5_common import A4, ART, ROOT, S1, ZALL, R16, check, key, read, sha, signed, verified
from layouts import density, hybrid
from lv_features import public_sources
from method import contrast, leaders
from populations import s1_scores
import numpy as np

def pair(option, scores, option_pairs=None):
    if option_pairs is None:
        return sorted(leaders(scores))
    deltas = []
    for p,q in option_pairs:
        delta, s = contrast(option,scores,p,q)
        deltas.append(delta)
    check(deltas, 'Contrast selection requires at least two options')
    i,j = np.triu_indices(len(scores),1)
    spread = np.abs(np.stack(deltas)[:,i] - np.stack(deltas)[:,j]).mean(axis=0)
    best = np.argmax(s[i] + s[j] + spread)
    return [int(i[best]),int(j[best])]

def inputs():
    rows,ranks,clips = public_sources()
    ids = {u:[r['clip_id'] for r in pool] for u,pool in ranks.items()}
    path = A4/'features/lv-options.npz'
    check(verified(path.with_suffix('.json')) == {'input':key([rows,ranks,clips]),'sha256':sha(path)},
          'A4 option bank binding mismatch')
    bank = {}
    with np.load(path,allow_pickle=False) as f:
        clips_flat, rel = f['clip_ids'].tolist(),f['rel']
        channels = np.stack([f[k] for k in ('gain_even6','gain_all','sentence_option','sentence_joint')],axis=-1)
        off = pos = 0
        for u,n,m in zip(f['uids'].tolist(),f['nclips'],f['nopts'],strict=True):
            check(u not in bank and rows[u]['uid']==u and ids[u]==clips_flat[off:off+n]
                  and m==len(rows[u]['options']), 'LV feature row mismatch '+u)
            bank[u] = rel[off:off+n],channels[pos:pos+n*m].reshape(n,m,-1)
            off += n
            pos += n*m
        check(off==len(rel)==len(clips_flat) and pos==len(channels) and bank.keys()==rows.keys(), 'LV bank coverage')
    return rows,ids,clips,bank,s1_scores(bank,verified(ART/'s1.json'),False)

def build(blind):
    rows,ids,clips,bank,scores = inputs()
    base = verified(A4/'reads/base/plan.json')['questions']
    questions, used = {},set()
    for u,row in rows.items():
        pool = ids[u]
        opt = bank[u][1]
        r8 = base[u]['views']['R8']
        check(row==base[u]['row'] and r8['clips']==pool[:8] and len(pool)>=16, 'LV retrieval row '+u)
        ranks = pair(opt,scores[u],[leaders(blind[u]['reads']['R8'])])
        check([i+1 for i in ranks]==blind[u]['pair_ranks'], 'Failed to reproduce A4 pair '+u)
        views = {}
        for arm,selected in ((S1,pair(opt,scores[u])), (ZALL,pair(opt,scores[u],combinations(range(opt.shape[1]),2)))):
            views[arm] = hybrid(clips,r8,[pool[i] for i in selected])
        views[R16] = density.make_view(clips,pool[:16],'control')
        questions[u] = dict(row=row,views=views)
        for view in views.values():
            used.update(view['clips'])
    return dict(questions=questions,clips={c:clips[c] for c in sorted(used)})

def context_limit(r):
    cfg = read(r.v4.CFG)
    model = read(Path(cfg['model'])/'config.json')
    return min(cfg['max_input_tokens'], cfg['max_model_len'],model['text_config']['max_position_embeddings'],
               r.processor().tokenizer.model_max_length)

def lengths(cells,limit):
    tokens = [c['tokens'] for c in cells]
    return dict(max_tokens=max(tokens),truncated=sum(n>limit for n in tokens),context_limit=limit)

def prepare(blind):
    from ledger import pin_frames
    from a5_common import CODE,reader
    r = reader(S1)
    expected = verified(CODE/'registration.A5.json')['prepared_index']
    root = ROOT/'prepared'
    plan = verified(root/'plan.json') if (root/'plan.json').exists() else build(blind)
    digest = key(plan)
    check(digest==expected['plan'] and plan['questions'].keys()==blind.keys(), 'Frozen A5 views differ')
    if not (root/'plan.json').exists():
        signed(root/'plan.json',plan)
    pin_frames(root,plan)
    shifts = {u:r.v4.shifts(len(q['row']['options'])) for u,q in plan['questions'].items()}
    check(sha(root/'source-jpegs.json')==expected['frames'], 'Frozen A5 frames differ')
    if (root/'requests.json').exists():
        req = verified(root/'requests.json')
    else:
        req = r.make_requests(plan,shifts)
    check(key(req)==expected['requests'], 'Frozen A5 request fingerprints differ')
    if not (root/'requests.json').exists():
        signed(root/'requests.json',req)
    signed(root/'index.json',expected)
    return plan,req,shifts,context_limit(r)
