"""The only outcome reader. Validate every scheduled receipt before opening labels."""
from s7 import *
from s7_state import frozen, load_signed, score, signed, stage_inputs
from datetime import datetime, timezone
import numpy as np

def prediction(options,aligned):
    values = np.mean(np.asarray(aligned,dtype=np.float64),axis=0)
    z = np.logaddexp.reduce(values)
    return sorted(options)[int(np.argmax(values-z))]

def predictions(root,identity,plan,req):
    use_density()
    from shared import shifts
    from hf import align
    result = {}
    for u,q in plan['questions'].items():
        labels = sorted(q['row']['options'])
        result[u] = {}
        for a in ARMS:
            aligned = []
            for k in shifts(len(labels)):
                v = score(root,identity,req[u][a][str(k)],len(labels))
                check(v is not None,'Missing reader forward: '+u+'/'+a+'/'+str(k))
                aligned.append(align(v,k))
            result[u][a] = prediction(labels,aligned)
    return result

def reserve_read(root,identity,pred):
    with (root/'sealed-read.json').open('x') as f:
        json.dump(dict(freeze=identity,utc=datetime.now(timezone.utc).isoformat(),questions=len(pred),
                       predictions_sha256=key(pred)),f)
        f.flush()
        os.fsync(f.fileno())

def outcomes(stage,questions=None):
    """Read the frozen population, irrespective of a caller's question selection."""
    _,_,_,gold = scored_outcomes(stage)
    return gold

def scored_outcomes(stage):
    check(stage in STAGES,'Unknown outcome stage')
    identity = frozen()
    plan,req,_ = stage_inputs(stage,identity)
    root = ART/stage
    ps = predictions(root,identity,plan,req)
    questions = plan['questions']
    if stage=='sealed':
        reserve_read(root,identity,ps)
    # Prefix authorization excludes open questions even during sealed analysis.
    result = {}
    with qpath(stage).open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        pos = 0
        while pos<len(m):
            h = HEADER.match(m,pos)
            check(h,'Question identity schema changed')
            u,v = (s.decode() for s in h.groups())
            end = m.find(b'\n',h.end())
            if end<0:
                end = len(m)
            if u in questions:
                p = PUBLIC.match(m,h.end())
                row = questions[u]['row']
                check(u not in result and row['video_id']==v and p and
                      (json.loads(p[1]),json.loads(p[2]))==(row['question'],row['options']),'Outcome row identity')
                target = re.compile(rb'(?:"retrieval_query": '+STRING+rb', )?"answer": "([A-H])"').match(m,p.end())
                check(target and target[1].decode() in row['options'],'Unexpected answer schema')
                intervals = None
                if stage=='lvbench':
                    marker = m.find(b', "clue_intervals": ',target.end(),end)
                    stop = m.find(b', "retriever": ',marker,end)
                    check(marker>=target.end() and stop>marker,'Missing LV clue time')
                    intervals = json.loads(m[marker+len(b', "clue_intervals": '):stop])
                    check(isinstance(intervals,list) and all(isinstance(i,list) and len(i)==2 and
                          i[0]<=i[1] for i in intervals),'Invalid LV clue time')
                result[u] = target[1].decode(),intervals
            pos=end+1
    check(result.keys()==questions.keys(),'Outcome population differs')
    return identity,plan,ps,result

def comparison(delta,videos):
    delta = np.asarray(delta,dtype=int)
    _,groups = np.unique(videos,return_inverse=True)
    counts = np.bincount(groups)
    totals = np.bincount(groups,weights=delta)
    rng = np.random.default_rng(RULES['bootstrap_seed'])
    draws = rng.integers(len(counts),size=(RULES['bootstrap_draws'],len(counts)))
    diffs = totals[draws].sum(1)/counts[draws].sum(1)
    return dict(fixes=int((delta==1).sum()),breaks=int((delta==-1).sum()),net=int(delta.sum()),
                accuracy_difference=float(delta.mean()),ci95=np.quantile(diffs,[.025,.975]).tolist())

def decision(stage,comparisons):
    if stage=='sealed':
        passed = all(comparisons[a]['net']>=n for a,n in zip(ARMS[1:],RULES['sealed_net']))
        return 'PASS' if passed else 'STOP'
    if stage=='test':
        passed = all(comparisons[a]['net']>=n and comparisons[a]['ci95'][0]>RULES['test_lower_bound_exclusive']
                     for a,n in zip(ARMS[1:],RULES['test_net']))
        return 'CLAIM_PASS' if passed else 'CLAIM_FAIL'
    return 'TRANSFER'

def analyze(stage):
    check(stage in STAGES,'Unknown outcome stage')
    root = ART/stage
    dest = root/'decision.json'
    if dest.exists():
        identity = frozen()
        stage_inputs(stage,identity)
        prior = load_signed(dest)
        check((prior['freeze'],prior['stage'])==(identity,stage),'Decision context mismatch')
        return prior
    identity,plan,ps,gold = scored_outcomes(stage)
    qs = plan['questions']
    uids = sorted(qs)
    videos = [qs[u]['row']['video_id'] for u in uids]
    flags = {a:np.array([ps[u][a]==gold[u][0] for u in uids],dtype=int) for a in ARMS}
    contrasts = {a:comparison(flags[ARMS[0]]-flags[a],videos) for a in ARMS[1:]}
    result = dict(stage=stage,freeze=identity,decision=decision(stage,contrasts),questions=len(uids),
                  videos=len(set(videos)),correct={a:int(v.sum()) for a,v in flags.items()},
                  accuracy={a:float(v.mean()) for a,v in flags.items()},comparisons=contrasts)
    if stage=='lvbench':
        from scripts.construct_evidence import gold_ids
        annotated = [u for u in uids if gold[u][1]]
        denominator = len(annotated)
        hits = {}
        for a in ARMS[:2]:
            hits[a] = np.array([bool(gold_ids(dict(clue_intervals=gold[u][1]),
                           [plan['clips'][c] for c in qs[u]['views'][a]['clips']])) for u in annotated],dtype=int)
        result['clue_time_hit_at_2'] = {a:dict(count=int(v.sum()),denominator=denominator,
            rate=float(v.mean()) if denominator else None) for a,v in hits.items()}
        result['clue_time_contrast'] = (comparison(hits[ARMS[0]]-hits[ARMS[1]],
            [qs[u]['row']['video_id'] for u in annotated]) if denominator else None)
    signed(dest,result)
    return result
