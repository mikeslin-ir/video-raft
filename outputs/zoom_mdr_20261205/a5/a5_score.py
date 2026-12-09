"""Commit every arm before reading the existing A4 outcome join."""
from a5_common import (A4,GOLD,HERE,NEW,R16,S1,Z,ZALL,_gold_access,check,
                       key,module_file,registration,s7,sha,signed,verified)
from method import leaders
import numpy as np

SECONDS = 'measured_reader_seconds'
METRICS = ('calls','visual_tokens','total_tokens','timed_calls',SECONDS)
ALIAS = 'R8→S1'
HYBRIDS = (Z,S1,ZALL)
def gated(arm):
    return 'R8→'+arm+' gated'

ARMS = ('R8','C2',Z,*NEW,ALIAS,*map(gated,HYBRIDS))

def derive(row,reads,resources):
    pred = {a:int(np.argmax(v)) for a,v in reads.items()}
    top,second = leaders(reads['R8'])
    margin = reads['R8'][top]-reads['R8'][second]
    views = {a:[a] for a in pred}
    views[Z] = ['R8',Z]
    pred[ALIAS],views[ALIAS] = pred[S1],['R8',S1]
    for arm in HYBRIDS:
        use_base = margin>=2
        pred[gated(arm)] = pred['R8'] if use_base else pred[arm]
        views[gated(arm)] = ['R8'] if use_base else ['R8',arm]
    costs = {a:{k:sum(resources[v][k] for v in passes) for k in METRICS} for a,passes in views.items()}
    return dict(uid=row['uid'],video=row['video'],options=row['options'],reads=reads,
                r8_margin=margin,predictions=pred,costs=costs)

def binding(rows,identity,population):
    check(key(sorted(rows))==population and all(
        r['uid']==u and set(r['predictions'])==set(ARMS) and all(
            type(p) is int and 0<=p<len(r['options']) for p in r['predictions'].values())
        for u,r in rows.items()),'Incomplete A5 predictions')
    preds = {u:r['predictions'] for u,r in rows.items()}
    return preds,dict(registration=identity,uid_hash=population,rows=key(rows),predictions=key(preds),
                      a4_commit=sha(A4/'commit.json'))

def commit(root,rows,identity,population):
    preds,packet = binding(rows,identity,population)
    signed(root/'blind-questions.json',rows)
    signed(root/'predictions.json',preds)
    signed(root/'commit.json',packet)

def committed_gold(root,identity,population):
    check(identity==registration(),'A5 scorer registration drift')
    rows = verified(root/'blind-questions.json')
    preds,packet = binding(rows,identity,population)
    check(verified(root/'commit.json')==packet and verified(root/'predictions.json')==preds,
          'A5 predictions differ from commit')
    parent = verified(A4/'commit.json')
    check(parent['uid_hash']==population,'A4 gold population mismatch')
    token = _gold_access.set(True)
    try:
        outcomes = verified(GOLD)
    finally:
        _gold_access.reset(token)
    pin = verified(HERE/'registration.json')['groups']['label_stream_only'][str(s7.qpath('lvbench'))]
    check(outcomes['label_sha256']==pin and outcomes['commit']==key(parent) and outcomes['rows'].keys()==rows.keys(),
          'A4 gold join binding mismatch')
    gold = {u:r['gold'] for u,r in outcomes['rows'].items()}
    check(all(type(g) is int and 0<=g<len(rows[u]['options']) for u,g in gold.items()),'Invalid A4 gold')
    return rows,gold,packet

def score(root,identity,population):
    rows,gold,packet = committed_gold(root,identity,population)
    us = sorted(rows)
    videos = [rows[u]['video'] for u in us]
    compare = module_file('a5_comparison',s7.CODE/'analyze.py').comparison
    flags = {a:np.array([rows[u]['predictions'][a]==gold[u] for u in us],int) for a in ARMS}
    comparisons = {}
    def paired(a,b):
        result = compare(flags[a]-flags[b],videos)
        comparisons.setdefault(a,{})[b] = result
        return result
    decisions = {}
    for variant,names in [('ungated',HYBRIDS),('gated',tuple(map(gated,HYBRIDS)))]:
        z,s,all_options = names
        zs,za,as1 = paired(z,s),paired(z,all_options),paired(all_options,s)
        decisions[variant] = {
            'reader-leader contrast beats relevance-only':zs['net']>0 and zs['ci95'][0]>0,
            "the reader's own leaders matter":za['net']>0 and za['ci95'][0]>0,
            'option-conditioned selection':za['net']<=0 and as1['net']>0 and as1['ci95'][0]>0}
        for control in (R16,'C2'):
            paired(z,control)
    arms = {}
    for a in ARMS:
        costs = [r['costs'][a] for r in rows.values()]
        timed = [c[SECONDS] for c in costs if c['calls']==c['timed_calls']]
        arms[a] = dict(correct=int(flags[a].sum()),accuracy=float(flags[a].mean()),
                       totals={k:sum(c[k] for c in costs) for k in METRICS},
                       fully_timed_questions=len(timed),median_p95_seconds=np.percentile(timed,[50,95]).tolist() if timed else None)
    decisions['narrow_compute_claim'] = arms[R16]['correct']>=arms[gated(Z)]['correct']
    decisions['accuracy_cost_candidate'] = S1 if arms[S1]['correct']>=arms[Z]['correct'] else Z
    return signed(root/'summary.json',dict(study='A5',purpose='exploratory LVBench development',registration=identity,
                  commit=key(packet),questions=len(us),videos=len(set(videos)),bootstrap=dict(unit='video',weight='question',draws=5000,seed=42),
                  arms=arms,paired=comparisons,decisions=decisions))
