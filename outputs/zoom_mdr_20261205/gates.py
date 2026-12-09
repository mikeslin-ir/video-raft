"""Gated outcome access and the immutable decision chain."""
import hashlib
import json
import math
import os
from functools import lru_cache
from context_z import ART, HERE, RULES, check, key, verified, sha, signed
import s7

def registration():
    return sha(HERE/'registration.json')

def smoke_learning(history):
    check([s['step'] for s in history]==list(range(1,21)),'Incomplete smoke step history')
    check(all(math.isfinite(s['grad_norm']) and s['grad_norm']>0 for s in history),'Invalid smoke gradients')
    first = next(s for s in history if s['lr']>0)
    return dict(first_positive_step=first['step'],first_change=first['adapter_change'],
                final_change=history[-1]['final_adapter_change'],min_grad_norm=min(s['grad_norm'] for s in history),
                update11_lr=history[10]['lr'])

def validate_smoke(report,identity):
    from smoke_probe import verify_parity
    check(report['registration']==identity and report['stage']=='m2smoke' and report['updates']==20,
          'Stale training smoke report')
    check(report['adapter_digest']==key(report['files']) and report['first_positive_step']==2,
          'Invalid smoke adapter or first update')
    for field in ('first_change','final_change'):
        ranks = report[field]
        check(len(ranks)==2 and all(r['changed_tensors']>0 and math.isfinite(r['max_abs_change'])
              and r['max_abs_change']>0 for r in ranks),'Missing two-rank adapter change')
    a,b = report['final_change']
    check(len(a['checksum'])==64 and a['checksum']==b['checksum'],'Smoke DDP checksum mismatch')
    check(math.isfinite(report['min_grad_norm']) and report['min_grad_norm']>0,'Invalid smoke gradients')
    resume = report['resume']
    lr11 = 2e-5*(10/12)
    check(resume['step']==10 and len(resume['ranks'])==2 and report['update11_lr']==lr11 and
          all(r['exact_tensors']==r['optimizer_states']>0 and r['optimizer_step']==r['last_epoch']==10
              and r['next_lr']==lr11 for r in resume['ranks']),'Incomplete smoke restart proof')
    # The same verifier gates fresh and cached checkpoint-specific parity evidence.
    verify_parity(report['parity'],dict(adapter_digest=report['adapter_digest']))

def successful_smoke(root,identity):
    from smoke_probe import choose_pair,probe_identity,verify_parity
    folder = root/'m2smoke'
    report = verified(folder/'report.json')
    validate_smoke(report,identity)
    parity = folder/'parity'
    req = verified(parity/'requests.json')
    plan = verified(parity/'plan.json')
    group = choose_pair(plan,req,'M2T-S1')
    proof = probe_identity(report['adapter_digest'],req,group)
    measured = verify_parity(report['parity'],proof)['measurements']
    check(all(row['option_count']==len(plan['questions'][row['request']['uid']]['row']['options'])
              for row in measured),'Parity option count differs from the smoke plan')
    check(report['parity']==verified(parity/'result.json') and report['resume']==verified(folder/'resume.json')
          and report['steps_sha256']==sha(folder/'steps.jsonl'),'Smoke evidence changed')
    with (folder/'steps.jsonl').open() as f:
        learning = smoke_learning([json.loads(line) for line in f])
    check(all(report[k]==v for k,v in learning.items()),'Smoke report disagrees with step history')
    return report

def a3_disclosure(held):
    arm = held['arms']['M2T-Z']
    return dict(amendment='A3', deviation=True,
                amendment_registration_sha256=sha(HERE/'registration.A3.json'),
                held=dict(decision=held['decision'], questions=RULES['questions']['held'],
                          M2T_Z_correct=arm['correct'], R8_correct=held['correct']['R8'],
                          paired_vs_R8=arm['paired_vs_R8']))

def a3_candidate(root, identity, fitrule, packet):
    from m2_adapter import finished
    expected = dict(arm='M2T-Z', adapter_digest=packet['adapter_digest'])
    check(identity == packet['base_registration_sha256'], 'A3 requires the registered A1 identity')
    decisions = {}
    for stage, status in (('open', 'PASS'), ('held', 'STOP')):
        raw = (root/stage/'decision.json').read_bytes()
        check(hashlib.sha256(raw).hexdigest() == packet[stage+'_decision_sha256'], 'A3 '+stage+' decision drift')
        record = json.loads(raw)
        d = decisions[stage] = record['payload']
        check(record['sha256'] == key(d) and d['stage'] == stage and d['registration'] == identity
              and d['fitrule'] == fitrule and d['decision'] == d['arms']['M2T-Z']['decision'] == status
              and d['adapter_digest'] == expected['adapter_digest'], 'A3 '+stage+' decision mismatch')
    held = decisions['held']
    check(held['selected'] is None and choose(held['arms']) is None
          and decisions['open']['strongest_control'] == 'C2', 'A3 requires held STOP and open control C2')
    check(finished(root, identity)[1] == expected['adapter_digest'], 'A3 adapter digest mismatch')
    return expected, held

def a3_decision(root, stage, expected, held):
    d = verified(root/stage/'decision.json')
    arm = expected['arm']
    delta = d['arms'][arm]['paired_vs_R8']
    passed = delta['net'] >= RULES['min_net_vs_R8'][stage] and delta['ci95'][0] > 0
    check(d['stage'] == stage and d['registration'] == held['registration'] and d['fitrule'] == held['fitrule']
          and d['selected'] == expected and d['adapter_digest'] == expected['adapter_digest']
          and all(d.get(k) == v for k,v in a3_disclosure(held).items()) and d['deviation'] is True
          and set(d['correct']) == {arm, 'C2', 'R8'} and delta['net'] == d['correct'][arm] - d['correct']['R8']
          and set(d['arms']) == set(RULES['A1']['arms'])
          and all(v['decision'] == 'SKIPPED' for a,v in d['arms'].items() if a != arm)
          and d['decision'] == d['arms'][arm]['decision'] == ('PASS' if passed else 'STOP'),
          'Invalid A3 '+stage+' decision')
    return d

def authorize(stage, root=ART, identity=None, binding=None):
    identity = registration() if identity is None else identity
    order = RULES['order']
    check(stage in (*order,'smoke','fit','fitrule','m2train','m2smoke','m2open','opendecide'),'Unknown stage')
    if stage=='m2train':
        successful_smoke(root,identity)
    if stage=='opendecide':
        return open_commits(root,identity)
    if stage=='m2open':
        from m2_adapter import finished
        finished(root,identity)
        zoom_complete = verified(root/'open/zoom-complete.json')
        check(zoom_complete['registration']==identity,'Missing current zoom open reads')
        stage = 'open'
    if stage not in order:
        return
    rule = verified(root/'fitrule.json')
    check(rule['registration']==identity, 'Stale fit rule')
    if stage in ('test','lvbench'):
        from ledger import a3_registration
        packet = a3_registration()
        if root.resolve() == ART.resolve() or identity == packet['base_registration_sha256']:
            expected, held = a3_candidate(root, identity, key(rule), packet)
            check(binding is None or binding == expected, 'A3 arm or adapter binding mismatch')
            if stage == 'lvbench':
                check(a3_decision(root, 'test', expected, held)['decision'] == 'PASS', 'LVBench requires A3 test PASS')
            if (root/stage/'decision.json').exists():
                a3_decision(root, stage, expected, held)
            return expected
    for prior in order[:order.index(stage)]:
        d = verified(root/prior/'decision.json')
        check((d['stage'],d['registration'],d['fitrule'],d['decision'])==
              (prior,identity,key(rule),'PASS'),stage+' requires '+prior+' PASS')

    if stage in ('test','lvbench'):
        opened = verified(root/'open/decision.json')
        held = verified(root/'held/decision.json')
        arm = choose(held['arms'])
        check(arm in RULES['A1']['arms'] and opened['arms'][arm]['decision']=='PASS','Invalid held winner')
        expected = dict(arm=arm,adapter_digest=None)
        if arm.startswith('M2T-'):
            from m2_adapter import finished
            expected['adapter_digest'] = finished(root,identity)[1]
            check(opened['adapter_digest']==held['adapter_digest']==expected['adapter_digest'],'Selected adapter changed')
        check(held['selected']==expected and (binding is None or binding==expected),'Winner binding mismatch')
        if stage=='lvbench':
            check(verified(root/'test/decision.json')['selected']==expected,'Test winner mismatch')
        return expected

def open_commits(root,identity):
    from m2_adapter import finished
    zoom = root/'open'
    trained = root/'m2open'
    first = verified(zoom/'zoom-complete.json')
    second = verified(trained/'complete.json')
    rule = verified(root/'fitrule.json')
    check(rule['registration']==first['registration']==second['registration']==identity and
          first['fitrule']==second['fitrule']==key(rule),'Stale open commitments')
    digest = finished(root,identity)[1]
    check(second['adapter_digest']==digest and second['zoom_commit']==key(first),'M2 open binding')
    frozen = verified(zoom/'zoom-predictions.json')
    all_preds = verified(trained/'predictions.json')
    check(first['predictions']==key(frozen) and second['predictions']==key(all_preds) and
          first['questions_sha256']==sha(zoom/'zoom-questions.json') and
          second['questions_sha256']==sha(trained/'questions.json'),'Open prediction receipt mismatch')
    check(frozen.keys()==all_preds.keys() and len(frozen)==RULES['questions']['open'],'Open prediction coverage')
    baseline = {'R8','C1','C2','C3','zoom','zoom_any','M2-S1','M2-G2'}
    all_arms = baseline | set(RULES['A1']['arms']) | set(RULES['exploratory_only'])
    check(all(set(frozen[u])==baseline and set(p)==all_arms and
              all(p[a]==v for a,v in frozen[u].items()) for u,p in all_preds.items()),
          'Missing or changed open arm predictions')
    return dict(registration=identity,fitrule=key(rule),adapter_digest=digest,
                zoom_commit=key(first),m2open_commit=key(second))

def protected_views(stage,phase,plan,root=ART,identity=None):
    if stage not in ('test','lvbench'):
        return
    admission = verified(root/stage/'admission.json')
    binding = authorize(stage,root,identity,admission)
    arm = binding['arm']
    control = verified(root/'open/decision.json')['strongest_control']
    follow = set()
    if arm!='M2T-S1':
        follow.add(dict(C1='R2',C2='C2',C3='extra')[control])
    if arm=='zoom':
        follow.add('zoom')
    expected = {'base':{'R8'},'followup':follow,'trained':{arm} if arm!='zoom' else set()}[phase]
    check(expected and plan['questions'] and all(set(q['views'])==expected for q in plan['questions'].values()),
          'Unauthorized reader arm')

def choose(arms):
    order = RULES['A1']['arms']
    candidates = [a for a in order if arms[a]['decision']=='PASS']
    return min(candidates,key=lambda a:(-arms[a]['paired_vs_R8']['net'],arms[a]['mean_calls'],order.index(a)),
               default=None)

def multi_summary(stage,rows,active,digest,*,a3=False):
    import numpy as np
    from context_z import module_file,OUT
    cmp = module_file('s7_comparison',OUT/'s7_final_20261204/analyze.py').comparison
    us = sorted(rows)
    check(len(us)==RULES['questions'][stage],'Gate population size')
    names = set(rows[us[0]]['predictions'])
    check(all(set(r['predictions'])==names for r in rows.values()),'Incomplete predictions')
    flags = {a:np.array([rows[u]['predictions'][a]==rows[u]['gold'] for u in us],int) for a in names}
    counts = {a:int(v.sum()) for a,v in flags.items()}
    best = max(RULES['open_controls'],key=counts.__getitem__) if stage=='open' else None
    arms = {}
    for a in RULES['A1']['arms']:
        if a not in active:
            arms[a] = dict(decision='SKIPPED')
            continue
        delta = cmp(flags[a]-flags['R8'],[rows[u]['video'] for u in us])
        passed = delta['ci95'][0]>0
        if stage=='open':
            passed &= counts[a]>=RULES['open_min_correct'] and (a=='M2T-S1' or counts[a]>counts[best])
        else:
            passed &= delta['net']>=RULES['min_net_vs_R8'][stage]
        arms[a] = dict(decision='PASS' if passed else 'STOP',correct=counts[a],paired_vs_R8=delta,
                       mean_calls=sum(rows[u]['costs'][a]['calls'] for u in us)/len(us))
        if a3:
            arms[a]['paired_vs_C2'] = cmp(flags[a]-flags['C2'],[rows[u]['video'] for u in us])
    result = dict(stage=stage,arms=arms,correct=counts,strongest_control=best,adapter_digest=digest,
                  decision='PASS' if any(x['decision']=='PASS' for x in arms.values()) else 'STOP')
    if stage=='held':
        arm = choose(arms)
        result['selected'] = dict(arm=arm,adapter_digest=digest if arm and arm!='zoom' else None) if arm else None
    return result

def outcome_once(stage,predictions,rows,clips,pairs,root=ART,identity=None):
    deny_smoke_labels()
    binding = authorize(stage,root,identity)
    check(stage in ('test','lvbench'), 'Outcome reader stage')
    frozen = verified(root/stage/'predictions.json')
    check(frozen==predictions and frozen.keys()==rows.keys()==pairs.keys()
          and len(frozen)==RULES['questions'][stage], 'Incomplete frozen predictions')
    check(verified(root/stage/'reader-binding.json')==dict(selected=binding,predictions=key(frozen)),
          'Protected prediction binding')
    control = verified(root/'open/decision.json')['strongest_control']
    required = {'R8',binding['arm']}
    if binding['arm']!='M2T-S1':
        required.add(control)
    check(all(set(p)==required for p in frozen.values()),'Protected prediction arms')
    dest = root/stage/'outcomes.json'
    if dest.exists():
        packet = verified(dest)
        check(packet['selected']==binding and packet['predictions']==key(frozen),'Outcome binding')
        return packet['outcomes']
    check(not (root/stage/'decision.json').exists(), 'Completed stage is missing its outcome receipt')
    # A crash between the reservation and atomic outcome commit fails closed.
    with (root/stage/'label-read.json').open('x') as f:
        json.dump(dict(selected=binding,predictions=key(frozen),registration=identity or registration()),f)
        f.flush()
        os.fsync(f.fileno())
    from scripts.construct_evidence import gold_ids
    outcomes = {}
    digest = hashlib.sha256()
    with input_access(stage,'labels',root,identity), s7.qpath(stage).open('rb') as f:
        for raw in f:
            digest.update(raw)
            r = json.loads(raw)
            u = r['uid']
            check(u not in outcomes and all(r[k]==rows[u][k] for k in ('uid','video_id','question','options')),
                  'Label identity mismatch')
            check(r['answer'] in r['options'], 'Invalid answer')
            chosen = [clips[c] for c in pairs[u]]
            hit = bool(gold_ids(r,chosen)) if r['clue_intervals'] else None
            outcomes[u] = [sorted(r['options']).index(r['answer']),hit]
    check(outcomes.keys()==frozen.keys(),'Missing labels')
    expected = verified(HERE/'registration.json')['groups']['label_stream_only'][str(s7.qpath(stage))]
    check(digest.hexdigest()==expected,'Label source drift')
    signed(dest,dict(selected=binding,predictions=key(frozen),outcomes=outcomes,label_file_sha256=digest.hexdigest()))
    return outcomes

def summarize(stage,rows):
    import numpy as np
    from context_z import module_file, OUT
    comparison = module_file('s7_comparison',OUT/'s7_final_20261204/analyze.py').comparison
    keys = sorted(rows)
    check(len(keys)==RULES['questions'][stage], 'Gate population size')
    methods = list(rows[keys[0]]['predictions'])
    flags = {m:np.array([rows[u]['predictions'][m]==rows[u]['gold'] for u in keys],int) for m in methods}
    counts = {m:int(v.sum()) for m,v in flags.items()}
    delta = comparison(flags['zoom']-flags['R8'],[rows[u]['video'] for u in keys])
    passed = delta['ci95'][0] > RULES['bootstrap']['lower_exclusive']
    winner = None
    if stage=='open':
        winner = max(RULES['open_controls'],key=counts.__getitem__)
        passed &= counts['zoom']>=RULES['open_min_correct'] and counts['zoom']>counts[winner]
    else:
        passed &= delta['net']>=RULES['min_net_vs_R8'][stage]
    return dict(stage=stage,correct=counts,paired_vs_R8=delta,decision='PASS' if passed else 'STOP',
                strongest_control=winner)

# Restrict the two mixed public/private JSONLs even in a helper imported by a
# controller. Public projection uses S7's prefix-only scanner after stage admission.
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
import sys
_access = ContextVar('zoom_outcome_access',default=None)
_protected_sources = {stage:s7.qpath(stage).resolve() for stage in ('test','lvbench')}

@contextmanager
def input_access(stage,purpose,root=ART,identity=None):
    if purpose=='labels':
        deny_smoke_labels()
    if stage in _protected_sources and s7.qpath(stage).resolve() == _protected_sources[stage]:
        check(root.resolve() == ART.resolve(), 'Protected population requires the registered artifact root')
    binding = authorize(stage,root,identity)
    if purpose=='labels':
        reservation = s7.read(root/stage/'label-read.json')
        check(reservation['selected']==binding and reservation['registration']==(identity or registration()) and
              not (root/stage/'outcomes.json').exists() and
              reservation['predictions']==verified(root/stage/'reader-binding.json')['predictions'],
              'Missing protected label reservation')
    check(stage in ('test','lvbench') and purpose in ('public','labels'),'Invalid input scope')
    token = _access.set((stage,purpose))
    try:
        yield
    finally:
        _access.reset(token)

def install_guard():
    protected = {s7.qpath(stage).resolve():stage for stage in ('test','lvbench')}
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0]))
        if _blind.get() is not None and path.name in ('train.json','train.jsonl','train-top8.jsonl',
                                                         'test.jsonl','lvbench_rag.jsonl','outcomes.json','label-read.json'):
            expected = {'train-top8.jsonl':'held','test.jsonl':'test','lvbench_rag.jsonl':'lvbench'}.get(path.name)
            projection = _access.get()
            fit_public = path.name=='train-top8.jsonl' and projection==('fit','fit_public')
            if not fit_public and (not expected or projection!=(expected,'smoke_public')):
                deny_smoke_labels()
        if path.name not in ('test.jsonl','lvbench_rag.jsonl'):
            return
        stage = protected.get(path.resolve())
        if stage and (_access.get() or (None,))[0]!=stage:
            raise PermissionError(stage+' requires gated public projection or reserved label read')
    sys.addaudithook(guard)

@contextmanager
def prediction_only():
    """Deny outcome access before a reservation or a label scope can be acquired."""
    audit = {'label_reads':0,'public_projections':[]}
    token = _blind.set(audit)
    try:
        yield audit
        check(audit['label_reads']==0,'Smoke attempted to read an outcome')
    finally:
        _blind.reset(token)

_blind = ContextVar('zoom_prediction_only',default=None)

def smoke_public(stage, selected):
    """Decode only the public prefix of the two selected rows in the mixed JSONL."""
    check(stage in ('held','test','lvbench') and len(selected)==2,'Invalid smoke projection')
    path = s7.CG/'inputs/train-top8.jsonl' if stage=='held' else s7.qpath(stage)
    return _public_prefixes(stage,set(selected),path,'smoke_public')

def fit_public():
    """Read only public prefixes of the registered Zoom fit subset."""
    subset = set(verified(ART/'s1.json')['subset'])
    check(len(subset)==1024,'Fit subset coverage')
    return _public_prefixes('fit',subset,s7.CG/'inputs/train-top8.jsonl','fit_public')

def _public_prefixes(stage,selected,path,purpose):
    import mmap
    audit = _blind.get()
    check(audit is not None,'Public projection requires prediction-only scope')
    rows = {}
    token = _access.set((stage,purpose))
    try:
        with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            pos = 0
            while pos<len(m):
                h = s7.HEADER.match(m,pos)
                check(h,'Unexpected public header')
                u,v = (x.decode() for x in h.groups())
                if u in selected:
                    p = s7.PUBLIC.match(m,h.end())
                    check(p and u not in rows,'Invalid public question '+u)
                    question,options = map(json.loads,p.groups())
                    rows[u] = dict(uid=u,video_id=v,question=question,options=options,retriever='simple')
                nl = m.find(b'\n',h.end())
                pos = len(m) if nl<0 else nl+1
    finally:
        _access.reset(token)
    check(rows.keys()==set(selected),'Incomplete smoke projection')
    audit['public_projections'].append(stage)
    return rows

def deny_smoke_labels():
    audit = _blind.get()
    if audit is not None:
        audit['label_reads'] += 1
        raise PermissionError('Smoke permits public question prefixes only')
