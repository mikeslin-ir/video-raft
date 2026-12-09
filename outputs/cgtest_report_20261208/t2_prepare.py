"""Build blinded T2 views and request fingerprints, using the frozen A3 public rows."""
from collections import defaultdict, Counter
from itertools import combinations
from t2_common import (ART, ARMS, BANK, C2, CODE, P, PHASES, POOL, R8, ROOT, S, TEST, Z,
                       ZA, ZOOM, cache_id, check, combine, distribution, install, key, reader,
                       runtime, score_path, sha, shifts, signed, verified)

def timeline(rows):
    videos={r['video_id'] for r in rows.values()}
    by_video=defaultdict(list)
    import json
    with POOL.open('rb') as f:
        for line in f:
            if line.split(b'"',8)[7].decode() in videos:
                c=json.loads(line)
                by_video[c['video_id']].append({k:c[k] for k in
                    ('clip_id','video_id','start_time','end_time','timestamp','caption','frame_files','source_id') if k in c})
    check(by_video.keys()==videos,'Missing test timeline')
    for clips in by_video.values():
        clips.sort(key=lambda c:c['start_time'])
        check(clips[0]['start_time']==0 and all(a['end_time']==b['start_time'] for a,b in zip(clips,clips[1:])),
              'Non-contiguous timeline')
    return by_video

def all_pair(option,scores):
    import numpy as np
    from method import contrast, standard
    deltas=np.stack([contrast(option,scores,a,b)[0] for a,b in combinations(range(option.shape[1]),2)])
    i,j=np.triu_indices(len(scores),1)
    s=standard(scores)
    best=np.argmax(s[i]+s[j]+np.abs(deltas[:,i]-deltas[:,j]).mean(axis=0))
    return [int(i[best]),int(j[best])]

def prepare():
    import numpy as np
    import runtime_z
    runtime()
    from layouts import hybrid
    from method import leaders,zoom_pair
    from populations import s1_scores
    from anchors import select
    from v5_common import s7_freeze
    reg=verified(ZOOM/'registration.json')['groups']['test']
    check(all(sha(p)==reg[str(p)] for p in (BANK,POOL)),'A3 public source drift')
    base=verified(TEST/'base/plan.json')
    old={a:verified(TEST/stage/'requests.json') for a,stage in PHASES.items()}
    layouts={a:verified(TEST/stage/'plan.json')['questions'] for a,stage in PHASES.items() if a!=R8}
    rows={u:q['row'] for u,q in base['questions'].items()}
    check(len(rows)==922 and key(sorted(rows))==s7_freeze()['uid_hashes']['test'],'A3 population drift')
    archived=verified(TEST/'predictions.json')
    check(key(archived)==verified(TEST/'reader-binding.json')['predictions'],'A3 prediction binding')
    by_video=timeline(rows)
    clips={c['clip_id']:c for timeline_ in by_video.values() for c in timeline_}
    ids,bank={},{}
    with np.load(BANK,allow_pickle=False) as f:
        us=f['uids'].tolist()
        check(len(us)==922 and set(us)==rows.keys(),'Test bank UID mismatch')
        names=f['clip_ids']
        for u,n,m,ix,rel,opt in zip(us,f['nclips'],f['nopts'],f['clip_rows'],f['rel'],f['option'],strict=True):
            ids[u]=names[ix[:n]].tolist()
            check(len(set(ids[u]))==n and m==len(rows[u]['options']) and
                  all(clips[c]['video_id']==rows[u]['video_id'] for c in ids[u]),'Feature/row mismatch '+u)
            bank[u]=(rel[:n],opt[:n,:m])
    scores=s1_scores(bank,verified(ART/'s1.json'),False)
    questions,pairs,used={}, {},set()
    r=reader(R8)
    for u,row in rows.items():
        pool,s,opt=ids[u],scores[u],bank[u][1]
        n=len(row['options'])
        r8=base['questions'][u]['views'][R8]
        check(set(row)=={'uid','video_id','options','question','retriever'} and row['uid']==u and
              pool[:8]==r8['clips'] and all(q[u]['row']==row for q in layouts.values()),'Public identity '+u)
        cells=old[R8][u][R8]
        vals={int(k):distribution(score_path(ART,cache_id(R8,c,int(k))),R8,c,int(k),n)['displayed']
              for k,c in cells.items()}
        full=list(r.v4.shifts(n))
        four=shifts(n)
        def top(ks):
            return leaders(combine([vals[k] for k in ks],ks))
        old_top=top(full)
        top4=top(four)
        def zoom(top_two):
            return [pool[i] for i in zoom_pair(opt,s,*top_two)]
        old_z=layouts[Z][u]['views'][Z]
        check(old_top[0]==archived[u][R8] and old_z['clips'][-2:]==zoom(old_top),'A3 selector parity '+u)
        chosen={Z:zoom(top4),S:[pool[i] for i in sorted(leaders(s))],ZA:[pool[i] for i in all_pair(opt,s)]}
        t,anchor,chosen[P]=select(row['question'],by_video[row['video_id']],pool,s,chosen[ZA])
        views={R8:r8,C2:layouts[C2][u]['views'][C2]}
        hybrids={}
        for a,pair in chosen.items():
            if tuple(pair) not in hybrids:
                hybrids[tuple(pair)]=hybrid(clips,r8,pair)
            views[a]=hybrids[tuple(pair)]
        if chosen[Z]==old_z['clips'][-2:]:
            check(views[Z]==old_z,'A3 hybrid parity '+u)
        pairs[u]=dict(pairs=chosen,seconds=t,anchor=anchor,old_z=old_z['clips'][-2:],leaders=top4,
                      old_leaders=old_top,old_shifts=full)
        questions[u]=dict(row=row,views=views)
        used.update(c for v in views.values() for c in v['clips'])
    plan=dict(questions=questions,clips={c:clips[c] for c in sorted(used)})
    signed(ROOT/'plan.json',plan)
    signed(ROOT/'pairs.json',pairs)
    print('Pinning source JPEGs',flush=True)
    from ledger import pin_frames
    pin_frames(ROOT,plan)
    pinned=verified(ROOT/'source-jpegs.json')
    for stage in PHASES.values():
        old_frames=verified(TEST/stage/'source-jpegs.json')
        check(all(old_frames[p]==pinned[p] for p in old_frames.keys() & pinned.keys()),'A3 frame drift')
    print('Rendering and fingerprinting unique question views',flush=True)
    small,aliases={},{}
    for u,q in questions.items():
        owners={}
        for a,v in q['views'].items():
            owner=owners.setdefault((a if a in (R8,C2) else 'hybrid',key(v)),a)
            aliases[u,a]=owner
        small[u]=dict(row=q['row'],views={a:q['views'][a] for a in owners.values()})
    rendered=r.make_requests(dict(questions=small,clips=plan['clips']),
                             {u:shifts(len(row['options'])) for u,row in rows.items()})
    req={u:{a:rendered[u][aliases[u,a]] for a in ARMS} for u in rows}
    for u in rows:
        for a in PHASES:
            if a!=Z or pairs[u]['pairs'][Z]==pairs[u]['old_z']:
                check(all(cell==old[a][u][a][k] for k,cell in req[u][a].items()),'A3 request drift '+u+' '+a)
    signed(ROOT/'requests.json',req)
    print('Prepared full T2 population',flush=True)

if __name__=='__main__':
    install('build')
    prepare()
