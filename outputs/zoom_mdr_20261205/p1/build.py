from p1_common import install,runtime_dirs,CODE,STUDY,ART,A4,A5,A6,ROOT,OUT,SIZE,ARMS,Z,S,B,N,A,reader,shifts
if __name__=='__main__':
    install('build')
from context_z import check,verified,signed,key
runtime_dirs()
import runtime_z
import sys
sys.path.insert(0,str(STUDY/'a5'))
from a5_plan import inputs as lv_inputs, pair, context_limit
runtime_dirs()
from cg_projection import load_inputs
from populations import s1_scores
from ranker import features,independent
from layouts import hybrid
from anchors import select
from replay import replay
from ledger import pin_frames
from itertools import combinations
from collections import defaultdict
import numpy as np
import json

def timeline(split,rows):
    videos={r['video_id'] for r in rows.values()}
    result=defaultdict(list)
    path=OUT/('lvbench' if split=='lvbench' else 'cgbench')/'simple_frames/evidence_pool.jsonl'
    with path.open('rb') as f:
        for line in f:
            if line.split(b'"',8)[7].decode() in videos:
                c=json.loads(line)
                result[c['video_id']].append({k:c[k] for k in ('clip_id','video_id','start_time','end_time',
                                                  'caption','frame_files','timestamp')})
    check(set(result)==videos,'Incomplete source timeline')
    for clips in result.values():
        clips.sort(key=lambda c:c['start_time'])
        check(clips[0]['start_time']==0 and all(a['end_time']==b['start_time'] for a,b in zip(clips,clips[1:])),
              'Source timeline gap')
    return result

def load_inputs_for_split(split):
    if split=='lvbench':
        rows,ids,clips,bank,scores=lv_inputs()
        base=verified(A4/'reads/base/plan.json')['questions']
        zold=sold=verified(A5/'prepared/plan.json')['questions']
    else:
        base=verified(ART/split/'base/plan.json')['questions']
        rows={u:q['row'] for u,q in base.items()}
        bank,ids,clips=load_inputs(split,base)
        scores=s1_scores(bank,verified(ART/'s1.json'),False)
        zold=verified(A6/'prepared'/split/'plan.json')['questions']
        sold=verified(ART/('m2open' if split=='open' else 'held')/'trained/plan.json')['questions']
    check(len(rows)==SIZE[split] and rows.keys()==zold.keys()==sold.keys()==base.keys(),'Population drift')
    return rows,ids,clips,bank,scores,base,zold,sold

def prepare(split):
    dest=ROOT/'prepared'/split
    if all((dest/name).is_file() for name in ('plan.json','pairs.json','source-jpegs.json')):
        return render(split,dest,verified(dest/'plan.json'))
    rows,ids,clips,bank,scores,base,zold,sold=load_inputs_for_split(split)
    model=verified(ROOT/'model.json')['models']
    timelines=timeline(split,rows)
    idea=replay(split,rows,ids,clips,scores)
    audit,questions,used={}, {},set()
    for u,row in rows.items():
        pool=ids[u]
        r8=base[u]['views']['R8']
        check(row==base[u]['row']==zold[u]['row']==sold[u]['row'] and r8['clips']==pool[:8]
              and len(set(pool))==len(pool),'Public row join '+u)
        rel,opt=bank[u]
        s=scores[u]
        time=rel[:,2].astype(float)
        i,j,x=features(s,time,opt)
        selected={}
        for arm,d in ((B,6),(N,5)):
            weights=model[str(d)]['weights']
            k=np.argmax(x[:,:d]@weights)
            ranks=[int(i[k]),int(j[k])]
            if arm==B:
                check(ranks==independent(s,time,opt,weights),'Scalar pair reproduction '+u)
            selected[arm]=[pool[z] for z in ranks]
        for arm,ref,ranks in ((Z,zold,pair(opt,s,combinations(range(opt.shape[1]),2))),(S,sold,pair(opt,s))):
            selected[arm]=[pool[z] for z in ranks]
            check(selected[arm]==ref[u]['views'][arm]['clips'][-2:],'Archived pair drift '+u)
        src=timelines[row['video_id']]
        t,anchor,selected[A]=select(row['question'],src,pool,s,selected[Z])
        if anchor and anchor not in clips:
            clips[anchor]=next(c for c in src if c['clip_id']==anchor)
        views={}
        by_pair={}
        for arm in ARMS:
            chosen=tuple(selected[arm])
            if chosen not in by_pair:
                by_pair[chosen]=hybrid(clips,r8,list(chosen))
            views[arm]=by_pair[chosen]
            used.update(views[arm]['clips'])
        check(views[Z]==zold[u]['views'][Z] and views[S]==sold[u]['views'][S],'Archived layout drift '+u)
        questions[u]=dict(row=row,views=views)
        audit[u]=dict(pairs=selected,seconds=t,anchor=anchor,idea_d=idea[u])
    plan=dict(questions=questions,clips={c:clips[c] for c in sorted(used)})
    signed(dest/'pairs.json',audit)
    signed(dest/'plan.json',plan)
    pin_frames(dest,plan)
    render(split,dest,plan)

def render(split,dest,plan):
    questions=plan['questions']
    rows={u:q['row'] for u,q in questions.items()}
    print(split,'rendering',flush=True)
    r=reader()
    check(context_limit(r)==32768,'Context drift')
    # Identical views share the same renderer invocation within a question.
    small={}
    aliases={}
    for u,q in questions.items():
        owners={}
        for a,v in q['views'].items():
            owners.setdefault(tuple(v['clips']),a)
            aliases[u,a]=owners[tuple(v['clips'])]
        small[u]=dict(row=q['row'],views={a:q['views'][a] for a in owners.values()})
    req=r.make_requests(dict(questions=small,clips=plan['clips']),{u:shifts(len(v['options'])) for u,v in rows.items()})
    signed(dest/'requests.json',{u:{a:req[u][aliases[u,a]] for a in ARMS} for u in rows})
    print(split,'done',flush=True)
if __name__=='__main__':
    for split in sys.argv[1:] or SIZE:
        prepare(split)
