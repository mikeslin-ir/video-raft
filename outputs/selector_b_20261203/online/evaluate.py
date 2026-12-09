"""Registered aggregate-only open decisions and paired, video-bootstrap reporting."""
from paths_b import ART,S1,archived_input,atomic,check_open,locked_json,read,require,sha
from readout import collect,s1
from reader_plan import archives
from online.freeze import LEDGER
from online.fit import block_root,committed
from online.reader import open_views,packet_inputs,score
from online.worker import launch_workers
from paths_b import object_hash

S4 = ART/'s4'
S6 = ART/'s6'
TIES = ('S1 incumbent','clue','replay','same-data supervised','S4','final GRPO')

def s4_gate(arm,start,div):
    return dict(qa=arm['correct']>=start['correct']-2,logp=arm['gold_logp']>=start['gold_logp'],
                distinct=div['expected_distinct']>=3,overlap=.85 <= div['expected_overlap'] <= 1.15)

def qualifies(arm,base):
    return arm['correct']>=112 and arm['gold_logp']>base['gold_logp']

def best_two(arms):
    eligible = [a for a in TIES if a in arms and qualifies(arms[a],arms['R2-mixed'])]
    return max(eligible,key=lambda a:arms[a]['correct'],default=None)

def four_gate(arms,best):
    return dict(qualifies=qualifies(arms['k4'],arms['R2-mixed']),
                beats_R4=arms['k4']['correct']>arms['R4']['correct'],
                gains_three=arms['k4']['correct']>=arms[best]['correct']+3)

def require_s4(passed=False):
    path = S4/'decision.json'
    require(path.is_file(),'S4 decision required')
    dec = read(path)
    require(dec['decision'] in ('PASS','STOP') and (not passed or dec['decision']=='PASS'),
            'S5 requires an S4 PASS')
    receipt = committed(6,False)
    require(dec['state']==receipt['state'] and dec['amendment']==sha(LEDGER)
            and dec['reader']==sha(S4/'open/freeze.json') and dec['metrics']==sha(S4/'metrics.json'),
            'S4 decision provenance')
    metrics = read(S4/'metrics.json')
    require(metrics['arms']['clue']==read(ART/'open/metrics.json')['arms']['clue'], 'Warm-start baseline drift')
    checks = s4_gate(metrics['arms']['S4'],metrics['arms']['clue'],receipt['metrics']['diversity'])
    require(dec['checks']==checks and (dec['decision']=='PASS')==all(checks.values()),'S4 gate mismatch')
    return dec

def ranking(i,control):
    root = block_root(i,control)
    if not (root/'ranking.json').exists():
        launch_workers('ranking',root,i,control)
    value = read(root/'ranking.json')
    require(value['state']==committed(i,control)['state'],'Stale ranking')
    return value['rank']

def open_arm(run, rankings, k, sources, provenance):
    actions = {a:{u:r[:k] for u,r in rows.items()} for a,rows in rankings.items()}
    geometry = 'mixed' if k==2 else 'k4'
    run.mkdir(parents=True,exist_ok=True)
    selection = run/'selection.json'
    locked_json(selection,dict(actions=actions,source=provenance,k=k,amendment=sha(LEDGER)))
    plan = open_views(actions,geometry)
    scores = score(run,plan,selection,'open',geometry,sources)
    return plan,scores

def local_dataset(run):
    packet = packet_inputs(run)
    plan = read(run/'manifest.json')
    check_open(plan['questions'])
    return plan,collect(run,plan,read(run/'requests.json'),object_hash(packet),'open')

def metrics(datasets, comparisons):
    design = archived_input('manifest.json')['questions']
    pools = read(ART/'open.json')
    rows, strata = [],{}
    for plan,scores in datasets:
        check_open(plan['questions'])
        require(scores.keys()==design.keys(),'Open score census')
    for u,q in design.items():
        hit_clips = {pools[u]['ids'][j-1] for j in q['clue_ranks']}
        outcomes,hits = {},{}
        for plan,scores in datasets:
            for a,s in scores[u].items():
                require(a not in outcomes,'Duplicate open arm')
                outcomes[a] = s
                hits[a] = bool(hit_clips.intersection(plan['questions'][u]['views'][a]['clips']))
        rows.append(dict(video=q['row']['video_id'],scores=outcomes))
        for a,b in comparisons:
            group = {(True,False):'gained-hit',(False,True):'lost-hit',(True,True):'both-hit',(False,False):'neither-hit'}[hits[a],hits[b]]
            counts = strata.setdefault(a+'/'+b,{}).setdefault(group,dict(questions=0,fixes=0,breaks=0))
            delta = outcomes[a]['correct']-outcomes[b]['correct']
            counts['questions']+=1
            counts['fixes']+=int(delta==1)
            counts['breaks']+=int(delta==-1)
    arms = {a:s1.summary([row['scores'][a] for row in rows]) for a in rows[0]['scores']}
    require(len(rows)==231 and [arms[a]['correct'] for a in ('S1 incumbent','R2-mixed','R8')]==[120,106,107],
            'Archived open baseline drift')
    return dict(arms=arms,contrasts=[s1.contrast(rows,a,b) for a,b in comparisons],first_clue=strata)

def baselines():
    run,identity,old,cells = archives()[0]
    check_open(old['questions'])
    names = {'S1 incumbent':'NEW-mixed','R2-mixed':'R2-mixed','R8':'R8'}
    plan = dict(questions={u:dict(row=q['row'],views={a:q['views'][b] for a,b in names.items()})
                           for u,q in old['questions'].items()})
    from dispatch import verified
    from paths_b import shifts
    scores = {}
    for u,q in old['questions'].items():
        scores[u] = {a:s1.outcome(q['row'],[verified(run,identity,u,k,b,old,cells)
                     for k in shifts(len(q['row']['options']))]) for a,b in names.items()}
    return [(plan,scores),local_dataset(ART/'open')]

def forward_seconds(datasets):
    return sum(s.get('forward_seconds',0) for _,scores in datasets for arms in scores.values() for s in arms.values())

def publish(root, m, dec, notes):
    locked_json(root/'metrics.json',m)
    text = ['# '+root.name.upper()+' open decision',*notes,s1.arm_table(m['arms'],231)]
    if m['contrasts']:
        text.append(s1.contrast_table(m['contrasts']))
    text.append('Question-weighted intervals resample whole videos 5,000 times. '
                'metrics.json includes first-clue strata and timing.')
    atomic(root/'REPORT.md','\n\n'.join(text)+'\n')
    locked_json(root/'decision.json',dict(**dec,amendment=sha(LEDGER),metrics=sha(root/'metrics.json')))

def stage4():
    receipt = committed(6,False)
    current = open_arm(S4/'open',{'S4':ranking(6,False)},2,[ART/'open'],{'S4':receipt['state']})
    m = metrics(baselines()+[current],[('S4',b) for b in ('clue','S1 incumbent','R2-mixed','R8')])
    div = receipt['metrics']['diversity']
    checks = s4_gate(m['arms']['S4'],m['arms']['clue'],div)
    decision = 'PASS' if all(checks.values()) else 'STOP'
    acquisition = [read(block_root(i)/'acquired.json')['accounting'] for i in range(1,7)]
    m.update(block_acquisitions=acquisition,diversity=div,open_reader_gpu_seconds=forward_seconds([current]),feature_timing=read(ART/'s2/timing.json'),
             selector_update_seconds=[committed(i,False)['metrics']['wall_seconds'] for i in range(1,7)],
             ranking_seconds=read(block_root(6)/'ranking.json')['wall_seconds'])
    publish(S4,m,dict(decision=decision,checks=checks,state=receipt['state'],reader=sha(S4/'open/freeze.json'),
                      open_reads=3),[f'{decision}. Open read 3 of 7 after 768 questions.',
                      f"Expected distinct pairs {div['expected_distinct']:.5f}, overlap {div['expected_overlap']:.5f}.",
                      f"Selector update wall seconds by block: {m['selector_update_seconds']}.",
                      f"Training forwards used {sum(a['reader_gpu_seconds'] for a in acquisition):.1f} GPU-seconds. "
                      f"The open read used {m['open_reader_gpu_seconds']:.1f} GPU-seconds."])

def archived_ranking(name):
    pools = read(ART/'open.json')
    if name=='S1 incumbent':
        data = read(S1/'picks.json')
        require(data.keys()==pools.keys() and all(v['ids']==pools[u]['ids'] for u,v in data.items()), 'S1 pool drift')
        values = {u:v['scores'] for u,v in data.items()}
    else:
        require(name in ('clue','replay'), 'Unknown archived ranker')
        packet = read(ART/'s2/picks-freeze.json')
        require(sha(ART/'s2/open-probabilities.json')==packet['probabilities'],'S2 rank provenance')
        values = {u:v['softmax'] for u,v in read(ART/'s2/open-probabilities.json')[name].items()}
    return {u:sorted(range(len(z)),key=lambda j:(-z[j],j))[:4] for u,z in values.items()}

def stage6():
    s4 = require_s4()
    passed = s4['decision']=='PASS'
    last = 26 if passed else 6
    control = committed(last,True)
    endpoint = committed(last,False)
    names = {'same-data supervised':ranking(last,True)}
    provenance = {'same-data supervised':control['state']}
    if passed:
        names['final GRPO'] = ranking(last,False)
        provenance['final GRPO'] = endpoint['state']
    refs = baselines()+[local_dataset(S4/'open')]
    current = open_arm(S6/'k2',names,2,[ART/'open',S4/'open'],provenance)
    comparisons = [(a,b) for a in names for b in ('S1 incumbent','R2-mixed','R8')]
    comparisons.append(('final GRPO' if passed else 'S4','same-data supervised'))
    data = refs+[current]
    m = metrics(data,comparisons)
    best = best_two(m['arms']) if passed else 'S1 incumbent'
    winner,k = best,2
    reads = 3+len(names)
    checks = {}
    new = [current]
    if passed and best:
        if best in names:
            rank = names[best]
        elif best=='S4':
            rank = ranking(6,False)
        else:
            rank = archived_ranking(best)
        four = open_arm(S6/'k4',{'k4':rank,'R4':{u:[0,1,2,3] for u in rank}},4,[],
                        dict(best=best,k2_reader=sha(S6/'k2/freeze.json')))
        new.append(four)
        reads += 2
        m = metrics(data+[four],comparisons+[('k4',b) for b in ('R4',best,'R2-mixed','R8')])
        checks = four_gate(m['arms'],best)
        if all(checks.values()):
            k = 4
    require(reads<=7,'Open-read budget exceeded')
    m.update(feature_timing=read(ART/'s2/timing.json'),open_reader_gpu_seconds=forward_seconds(new),
             selector_timing={a:read(block_root(last,a=='same-data supervised')/'ranking.json')['wall_seconds'] for a in names})
    scope = 'S4+S5' if passed else 'S4 only'
    notes = [f'Chosen ranking {winner}, k = {k}.' if winner else 'No k=2 qualifier. Selection stopped.',
             f'Control training data covered {scope}. Cumulative full-open reads {reads} of 7.']
    if not passed:
        notes.append('S4 stopped expansion. The 768-question result supplies the truncated GRPO endpoint. '
                     'The supervised read is descriptive and S1 retains the incumbent position.')
    publish(S6,m,dict(decision='SELECTED' if winner else 'STOP',winner=winner,k=k if winner else None,
                      best_k2=best,k4_checks=checks,open_reads=reads,control_scope=scope,states=provenance,
                      s4_decision=sha(S4/'decision.json'),grpo_endpoint=endpoint['state'],
                      readers={p.name:sha(p/'freeze.json') for p in [S6/'k2']+([S6/'k4'] if checks else [])}),notes)
