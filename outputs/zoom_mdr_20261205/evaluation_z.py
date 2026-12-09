"""Two reader passes and blinded prediction publication."""
import numpy as np
from context_z import ART, RULES, check, key, sha, signed, verified
from gates import a3_disclosure, authorize, outcome_once, registration, multi_summary
from method import fit_rules, leaders, predict, zoom_pair
from layouts import build, hybrid
from populations import load
from runtime_z import setup
from hf import align

def combine(displayed,shifts,extra=False):
    scores = np.mean([align(v,k) for v,k in zip(displayed,shifts,strict=True)],axis=0)
    return (scores[::-1] if extra else scores).tolist()

def phase(stage,phase_name,plan,cards):
    from gates import protected_views
    protected_views(stage,phase_name,plan)
    r = setup(stage+'/'+phase_name)
    shifts = {u:r.v4.shifts(len(q['row']['options'])) for u,q in plan['questions'].items()}
    run = stage+'/'+phase_name
    from ledger import pin_frames
    pin_frames(ART/run,plan)
    results = r.acquire(run,plan,shifts,cards,test=stage=='test',
                        validation=stage if stage in ('open','lvbench') else None)
    req = verified(ART/run/'requests.json')
    physical = {}
    rows = {}
    for u,arms in results.items():
        reads,resources = {},{}
        for arm,values in arms.items():
            reads[arm] = combine(values,shifts[u],arm=='extra')
            view = plan['questions'][u]['views'][arm]
            metrics = dict(calls=len(values),visual_tokens=len(values)*view['visual_tokens'],
                           total_tokens=0,fresh=0,fresh_visual_tokens=0,seconds=0.,
                           timed_calls=0,measured_reader_seconds=0.)
            for k in shifts[u]:
                cell = req[u][arm][str(k)]
                receipt = r.cached_receipt(cell,k,len(values[0]))
                src = receipt['source']
                metrics['total_tokens'] += cell['tokens']
                if isinstance(src,dict) and 'worker_seconds' in src:
                    metrics['timed_calls'] += 1
                    metrics['measured_reader_seconds'] += src['worker_seconds']
                if isinstance(src,dict) and src.get('stage')==run:
                    record_physical(physical,r.cache_key(cell,k),view['visual_tokens'],src['worker_seconds'])
                    metrics['fresh'] += 1
                    metrics['fresh_visual_tokens'] += view['visual_tokens']
                    metrics['seconds'] += src['worker_seconds']
            resources[arm] = metrics
        rows[u] = dict(reads=reads,resources=resources)
    signed(ART/run/'physical.json',physical)
    return rows

def record_physical(requests, fingerprint, visual_tokens, worker_seconds):
    work = [visual_tokens,worker_seconds]
    check(requests.setdefault(fingerprint,work)==work,'Inconsistent shared reader receipt')

def stage_costs(stage, phases, rows):
    physical = {}
    for name in phases:
        for fingerprint,(tokens,seconds) in verified(ART/stage/name/'physical.json').items():
            record_physical(physical,fingerprint,tokens,seconds)
    methods = {}
    for row in rows.values():
        methods.update(row['costs'])
    latency = {}
    for arm in methods:
        timed = [r['costs'][arm]['measured_reader_seconds'] for r in rows.values()
                 if arm in r['costs'] and r['costs'][arm].get('timed_calls')==r['costs'][arm]['calls']]
        latency[arm] = dict(fully_timed_questions=len(timed),
                            p50_p95_seconds=np.percentile(timed,[50,95]).tolist() if timed else None)
    return dict(latency=latency,physical=dict(fresh_forwards=len(physical),
                              visual_tokens=sum(v[0] for v in physical.values()),
                              worker_seconds=sum(v[1] for v in physical.values())),
                costs={m:{k:sum(r['costs'].get(m,{}).get(k,0) for r in rows.values()) for k in cost}
                       for m,cost in methods.items()})

def costs(resources):
    arms = {'R8':['R8'],'zoom':['R8','zoom'],'C1':['R8','R2'],'C2':['C2'],
            'C3':['R8','extra'],'M2-G2':['M2-G2'],'M2-S1':['M2-S1']}
    for name in ('M2T-S1','M2T-R8','M2T-G2'):
        arms[name] = [name]
    arms['M2T-Z'] = ['R8','M2T-Z']
    return {m:{k:sum(resources[v][k] for v in views) for k in resources['R8']}
            for m,views in arms.items() if all(v in resources for v in views)}

def run(stage,cards):
    binding = authorize(stage)
    if stage=='opendecide':
        return decide_open(binding)
    root = ART/stage
    final = root/('zoom-complete.json' if stage=='open' else 'decision.json' if stage in RULES['order'] else 'reads.json')
    if stage=='smoke':
        from smoke_z import run_smoke
        return run_smoke(cards)
    if stage=='m2open':
        return trained_open(cards)
    if final.exists():
        return verified(final)
    active = ['zoom']
    controls = []
    digest = None
    if stage=='open':
        controls = ['R2','C2','extra','M2-G2','M2-S1']
    elif stage=='fit':
        controls = ['R2']
    else:
        opened = verified(ART/'open/decision.json')
        active = ([a for a in RULES['A1']['arms'] if opened['arms'][a]['decision']=='PASS']
                  if stage=='held' else [binding['arm']])
        if any(a!='M2T-S1' for a in active):
            controls = [dict(C1='R2',C2='C2',C3='extra')[opened['strongest_control']]]
        if any(a.startswith('M2T-') for a in active):
            from m2_adapter import finished
            digest = finished()[1]
            check(digest==opened['adapter_digest'],'Adapter changed after open')
    if binding:
        signed(root/'admission.json',binding)
    data = load(stage,cards)
    rows = phase(stage,'base',build(data,['R8']),cards)
    pairs = {}
    for u,row in rows.items():
        a,b = row['leaders'] = leaders(row['reads']['R8'])
        pairs[u] = (sorted(leaders(data['s1'][u])) if active==['M2T-S1'] else
                    zoom_pair(data['bank'][u][1],data['s1'][u],a,b))
    phases = ['base']
    for name,arms in [('followup',(['zoom'] if 'zoom' in active else [])+controls),
                      ('trained',[a for a in active if a.startswith('M2T-')])]:
        if not arms:
            continue
        plan = build(data,arms,pairs)
        extra = phase(stage,name,plan,cards)
        phases.append(name)
        for u,r in rows.items():
            r['reads'].update(extra[u]['reads'])
            r['resources'].update(extra[u]['resources'])
            hybrids = [a for a in arms if a.startswith(('M2-','M2T-'))]
            if hybrids:
                r['dense_pairs'] = {a:plan['questions'][u]['views'][a]['clips'][-2:] for a in hybrids}
                r['dense_pair_ranks'] = {a:[1+data['ids'][u].index(c) for c in pair]
                                         for a,pair in r['dense_pairs'].items()}
    for u,r in rows.items():
        r['video'] = data['rows'][u]['video_id']
        r['costs'] = costs(r['resources'])
        r['pair_ranks'] = [i+1 for i in pairs[u]]
        r['pair_clips'] = [data['ids'][u][i] for i in pairs[u]]
        r['options'] = sorted(data['rows'][u]['options'])
    accounting = stage_costs(stage,phases,rows)
    if stage=='fit':
        for u,r in rows.items():
            r['gold'] = r['options'].index(data['rows'][u]['answer'])
            r['gold_in_top2'] = r['gold'] in r['leaders']
            r['pair_clue_hit'] = bool(set(data['clues'][u]).intersection(pairs[u]))
        signed(root/'costs.json',accounting)
        signed(final,rows)
        return dict(questions=len(rows),output=str(final),**accounting)
    frozen_rule = verified(ART/'fitrule.json')
    for r in rows.values():
        r['predictions'],r['switch_probability'] = predict(r,frozen_rule['rule'])
        if stage in ('held','test','lvbench'):
            r['predictions'].pop('zoom_any',None)
    preds = signed(root/('zoom-predictions.json' if stage=='open' else 'predictions.json'),{u:r['predictions'] for u,r in rows.items()})
    if stage=='open':
        qpath = root/'zoom-questions.json'
        signed(qpath,rows)
        return signed(final,dict(registration=registration(),fitrule=key(frozen_rule),
                                 predictions=key(preds),questions_sha256=sha(qpath),**accounting))
    if stage in ('test','lvbench'):
        signed(root/'reader-binding.json',dict(selected=binding,predictions=key(preds)))
        outcomes = outcome_once(stage,preds,data['rows'],data['clips'],{u:r['pair_clips'] for u,r in rows.items()})
    else:
        reference_rows = data['rows']
        outcomes = {u:(r['options'].index(reference_rows[u]['answer']),bool(set(data['clues'][u]).intersection(pairs[u])))
                    for u,r in rows.items()}
    for u,r in rows.items():
        r['gold'],r['pair_clue_hit'] = outcomes[u]
        r['gold_in_top2'] = r['gold'] in r['leaders']
        if 'zoom' in r['predictions']:
            r['decision'] = 'keep' if r['predictions']['zoom']==r['leaders'][0] else 'switch'
        if stage=='held':
            r['clue_hits'] = {a:any(data['ids'][u].index(c) in data['clues'][u] for c in pair)
                              for a,pair in r.get('dense_pairs',{}).items()}
    qpath = root/'questions.json'
    signed(qpath,rows)
    held = verified(ART/'held/decision.json') if binding else None
    deviation = bool(held and held['decision'] == 'STOP')
    result = multi_summary(stage,rows,active,digest,a3=deviation)
    if binding:
        result['selected'] = binding
    if deviation:
        result.update(a3_disclosure(held))
    result.update(registration=registration(),fitrule=key(frozen_rule),questions_sha256=sha(qpath),**accounting)
    return signed(final,result)

def trained_open(cards):
    from m2_adapter import finished
    _,digest = finished()
    root = ART/'open'
    complete = verified(root/'zoom-complete.json')
    check(complete['registration']==registration() and complete['questions_sha256']==sha(root/'zoom-questions.json')
          and complete['fitrule']==key(verified(ART/'fitrule.json')),'Missing frozen zoom open reads')
    if (ART/'m2open/complete.json').exists():
        authorize('opendecide')
        return verified(ART/'m2open/complete.json')
    rows = verified(root/'zoom-questions.json')
    frozen = verified(root/'zoom-predictions.json')
    check(complete['predictions']==key(frozen) and frozen=={u:r['predictions'] for u,r in rows.items()},
          'Zoom predictions differ from committed rows')
    base = verified(root/'base/plan.json')
    follow = verified(root/'followup/plan.json')
    clips = {**base['clips'],**follow['clips']}
    for u,q in base['questions'].items():
        frozen = follow['questions'][u]['views']
        r8 = q['views']['R8']
        pair = frozen['zoom']['clips']
        check(pair==rows[u]['pair_clips'] and rows[u]['leaders']==leaders(rows[u]['reads']['R8']),
              'Frozen zoom pair mismatch')
        q['views'] = {'M2T-R8':r8,'M2T-S1':frozen['M2-S1'],'M2T-G2':frozen['M2-G2'],
                      'M2T-Z':hybrid(clips,r8,pair)}
    base['clips'] = clips
    results = phase('m2open','trained',base,cards)
    for u,r in rows.items():
        r['adapter_digest'] = digest
        r['reads'].update(results[u]['reads'])
        r['resources'].update(results[u]['resources'])
        r['costs'] = costs(r['resources'])
        r['costs']['M2T-Z-fuse'] = r['costs']['M2T-Z']
        for a,lp in results[u]['reads'].items():
            r['predictions'][a] = int(np.argmax(lp))
        r['predictions']['M2T-Z-fuse'] = int(np.argmax(.5*np.array(r['reads']['R8'])+.5*np.array(r['reads']['M2T-Z'])))
        views = base['questions'][u]['views']
        for a,old in [('M2T-G2','M2-G2'),('M2T-S1','M2-S1')]:
            check(r['dense_pairs'][old]==views[a]['clips'][-2:],'Open hybrid pair changed')
            r['dense_pairs'][a] = r['dense_pairs'][old]
            r['dense_pair_ranks'][a] = r['dense_pair_ranks'][old]
        r['dense_pairs']['M2T-Z'] = r['pair_clips']
        r['dense_pair_ranks']['M2T-Z'] = r['pair_ranks']
        r['costs']['zoom_any'] = r['costs']['zoom']
    trained = ART/'m2open'
    signed(trained/'questions.json',rows)
    preds = signed(trained/'predictions.json',{u:r['predictions'] for u,r in rows.items()})
    accounting = stage_costs('m2open',['trained'],rows)
    return signed(trained/'complete.json',dict(adapter_digest=digest,registration=registration(),
                  fitrule=complete['fitrule'],zoom_commit=key(complete),predictions=key(preds),
                  questions_sha256=sha(trained/'questions.json'),**accounting))

def open_outcomes(binding,rows):
    import os
    from gates import deny_smoke_labels
    from populations import open_clue_ranks
    from validation_v5 import reference
    deny_smoke_labels()
    check(binding==authorize('opendecide'),'Open label admission mismatch')
    root = ART/'open'
    dest = root/'outcomes.json'
    if dest.exists():
        packet = verified(dest)
        check(packet['binding']==binding,'Stale open outcomes')
        return packet['outcomes']
    base = verified(root/'base/plan.json')['questions']
    clues = open_clue_ranks()
    check(base.keys()==rows.keys()==clues.keys(),'Open UID mismatch')
    # An interrupted read fails closed. A completed join can be replayed.
    with (root/'label-read.json').open('x') as f:
        import json
        json.dump(binding,f)
        f.flush()
        os.fsync(f.fileno())
    labels = reference('open')['questions']
    check(labels.keys()==rows.keys(),'Open label population')
    outcomes = {}
    for u,r in rows.items():
        ref = labels[u]
        row = ref['row']
        check(all(row[k]==v for k,v in base[u]['row'].items()) and
              ref['views']['R8']['clips']==base[u]['views']['R8']['clips'],'Open label identity mismatch')
        clue_ranks = {i+1 for i in clues[u]}
        gold = r['options'].index(row['answer'])
        outcomes[u] = dict(gold=gold,gold_in_top2=gold in r['leaders'],
                           pair_clue_hit=bool(clue_ranks.intersection(r['pair_ranks'])),
                           clue_hits={a:bool(clue_ranks.intersection(pair)) for a,pair in r['dense_pair_ranks'].items()})
    signed(dest,dict(binding=binding,outcomes=outcomes))
    return outcomes

def decide_open(binding):
    root = ART/'open'
    if (root/'decision.json').exists():
        result = verified(root/'decision.json')
        check(result['commitments']==binding,'Open decision binding mismatch')
        return result
    trained = ART/'m2open'
    rows = verified(trained/'questions.json')
    preds = verified(trained/'predictions.json')
    check(preds=={u:r['predictions'] for u,r in rows.items()},'Open rows disagree with predictions')
    signed(root/'predictions.json',preds)
    outcomes = open_outcomes(binding,rows)
    for u,r in rows.items():
        r.update(outcomes[u])
        r['decision'] = 'keep' if r['predictions']['zoom']==r['leaders'][0] else 'switch'
    signed(root/'questions.json',rows)
    result = multi_summary('open',rows,RULES['A1']['arms'],binding['adapter_digest'])
    result['held_schedule'] = {a:'RUN' if d['decision']=='PASS' else 'SKIPPED' for a,d in result['arms'].items()}
    complete = verified(trained/'complete.json')
    physical = verified(root/'zoom-complete.json')['physical']
    accounting = {k:complete[k] for k in ('costs','latency','physical')}
    for k in physical:
        accounting['physical'][k] += physical[k]
    return signed(root/'decision.json',dict(result,registration=registration(),fitrule=binding['fitrule'],
                  commitments=binding,questions_sha256=sha(root/'questions.json'),**accounting))

def fitrule():
    rows = verified(ART/'fit/reads.json')
    from method import population
    check(set(rows)==set(population()[0]),'Missing fit reads')
    for r in rows.values():
        check(all(a in r['reads'] for a in RULES['fit_arms']), 'Missing fit arm')
    rule = fit_rules(rows)
    for r in rows.values():
        r['predictions'],r['switch_probability'] = predict(r,rule)
        r['decision'] = 'keep' if r['predictions']['zoom']==r['leaders'][0] else 'switch'
    signed(ART/'fit/questions.json',rows)
    return signed(ART/'fitrule.json',dict(registration=registration(),fit=sha(ART/'fit/reads.json'),
                  s1=sha(ART/'s1.json'),physical=dict(fresh_forwards=0,visual_tokens=0,worker_seconds=0),rule=rule))
