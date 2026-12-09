from context_z import ART, RULES, key, read, verified
from method import population, hashed, v4

def budget(stage):
    if stage in ('m2train','m2smoke'):
        smoke = stage=='m2smoke'
        n = 320 if smoke else 5880
        timing = ART/'m2smoke/report.json'
        steps = 20 if smoke else 368
        gpu_h = (verified(timing)['seconds_per_update']*steps*2/3600 if timing.exists() else
                 (51159-2749)/3600*n/(2*3229))
        return dict(stage=stage,questions=320 if smoke else 2940,logical_forwards=n+6*int(smoke),
                    training_forwards=n,optimizer_updates=steps,training_gpu_h=round(gpu_h,4),
                    parity_forwards=6*int(smoke),parity_gpu_h=round(6*2.98/3600,4) if smoke else 0)
    if stage in ('held','test','lvbench','m2open'):
        return evaluation_budget(stage)
    if stage in ('fitrule','opendecide'):
        return dict(stage=stage,questions=1024 if stage=='fitrule' else RULES['questions']['open'],logical_forwards=0,cache_reuse=0,reader_gpu_h=0)
    if stage=='smoke':
        from smoke_data import cohorts
        samples = cohorts()
        shifts = {part:sum(len(v4.shifts(n)) for n in ns.values()) for part,ns in samples.items()}
        n = shifts['fit']
        count = sum(map(len,samples.values()))
    elif stage=='fit':
        import numpy as np
        us = verified(ART/'s1.json')['subset']
        with np.load(v4.EVIDENCE/'evidence-train.npz') as b:
            counts = dict(zip(b['uids'].tolist(),b['nopts'].tolist(),strict=True))
        n = sum(len(v4.shifts(counts[u])) for u in us)
        count = len(us)
    else:
        count = RULES['questions'][stage]
        n = {'open':1044,'test':4152,'lvbench':6196}[stage]
    timing = ART/'smoke/timing.json'
    seconds = verified(timing) if timing.exists() else {'C2':6.,'M2-S1':2.98}
    latency = {'R8':2.98,'extra':2.98,'R2':2.1,'zoom':2.1,**seconds,'M2-G2':seconds['M2-S1']}
    arms = ['R8','zoom']
    receipt = ART/'open/decision.json'
    pending_control = False
    if stage=='fit':
        arms = list(RULES['fit_arms'])
    elif stage in ('smoke','open'):
        arms += ['R2','C2','extra']
    elif receipt.exists():
        arms += [{'C1':'R2','C2':'C2','C3':'extra'}[verified(receipt)['strongest_control']]]
    else:
        pending_control = True
    if stage in ('smoke','open'):
        arms += ['M2-S1']
    if stage in ('smoke','open'):
        arms += ['M2-G2']
    credit = dict.fromkeys(arms,0)
    if stage=='open':
        credit.update(verified(ART/'open-cache-audit.json')['matches'])
    fixed = ART/'fixed-cache-audit.json'
    known = set()
    if stage in ('fit','held') and fixed.exists():
        known = {(u,a,k) for u,a,k,*_ in verified(fixed)[stage] if a in arms}
        for a in credit:
            credit[a] = sum(x[1]==a for x in known)
    completed = known.copy()
    from runtime_z import setup
    for phase in ('base','followup','timing'):
        r = setup(stage+'/'+phase)
        path = ART/stage/phase/'requests.json'
        if not path.exists():
            continue
        req = verified(path)
        plan = verified(path.with_name('plan.json'))
        seen = set()
        for u,views in req.items():
            for a,cells in views.items():
                for k,c in cells.items():
                    ident = r.cache_key(c,int(k))
                    if r.cached(c,int(k),len(plan['questions'][u]['row']['options'])) is not None or ident in seen:
                        completed.add((u,a,k))
                    seen.add(ident)
        for a in credit:
            credit[a] = max(credit[a],sum(x[1]==a for x in completed))
    planned = dict.fromkeys(arms,n)
    if stage=='smoke':
        planned['R8'] = planned['zoom'] = sum(shifts.values())
    remaining = sum(planned[a]-v for a,v in credit.items())
    seconds_total = sum(latency[a]*(planned[a]-v) for a,v in credit.items())
    bounds = [seconds_total]*2
    if pending_control:
        remaining += n
        bounds = [seconds_total+n*t for t in (min(latency[a] for a in ('R2','extra','C2')),
                                               max(latency[a] for a in ('R2','extra','C2')))]
    result = dict(stage=stage,questions=count,shifts_per_arm=n,arms=arms,
                  logical_forwards=sum(planned.values())+n*int(pending_control),verified_reuse=credit,
                  fresh_forward_upper=remaining,reader_gpu_h=[round(x/3600,4) for x in bounds],
                  timing_source='eight-question smoke' if timing.exists() else 'C2=6s, M2=2.98s provisional until smoke',
                  feature_gpu_h=0.1425 if stage=='lvbench' else 0.)
    if stage=='smoke':
        replays = 0 if (ART/'smoke/parity/result.json').exists() else 6
        hours = round((seconds_total+replays*latency['R8'])/3600,4)
        result.update(questions_by_split={s:len(ns) for s,ns in samples.items()},
                      option_counts={s:sorted(set(ns.values())) for s,ns in samples.items()},
                      cg_option_range=[5,8],shifts_per_arm=planned,parity_replays=6,
                      logical_forwards=sum(planned.values())+6,fresh_forward_upper=remaining+replays,
                      reader_gpu_h=[hours,hours],gpus=[0,1],
                      cache_assumption='Isolated smoke scores. Adaptive duplicates may reduce fresh work.')
        from smoke_data import lv_work_counts
        items = lv_work_counts(samples['lvbench'])
        # Include the first Qwen batch, which is encoded twice for recovery.
        result.update(encoder_items=items,qwen_replayed_items=min(48,items['qwen']),
                      feature_gpu_h=round((items['qwen']+min(48,items['qwen']))*0.13933/85973+
                                          items['siglip']*0.003157/7691,5))
        return result
    if pending_control:
        result['conditional_control']='one of C1/C2/C3 from open; estimate spans their costs'
    result['cache_assumption']='Additional exact archive hits and adaptive cross-arm duplicates reduce the estimate.'
    return result

def evaluation_budget(stage):
    from itertools import combinations
    n = dict(held=1303,test=4152,lvbench=6196,m2open=1044)[stage]
    questions = RULES['questions']['open' if stage=='m2open' else stage]
    times = {'R8':2.98,'zoom':2.10,'R2':2.10,'C2':6.,'extra':2.98,'M2-S1':2.98}
    if (ART/'smoke/timing.json').exists():
        times.update(verified(ART/'smoke/timing.json'))
    if stage=='m2open':
        return dict(stage=stage,questions=questions,shifts_per_arm=n,logical_forwards=n*4,
                    arms=['M2T-S1','M2T-Z','M2T-R8','M2T-G2'],fusion_extra_forwards=0,
                    fresh_forward_upper=n*4,reader_gpu_h=round(n*(3*times['M2-S1']+times['R8'])/3600,4))
    order = RULES['A1']['arms']
    subsets = [list(g) for size in range(1,4 if stage=='held' else 2) for g in combinations(order,size)]
    controls = RULES['open_controls']
    if (ART/'open/decision.json').exists():
        opened = verified(ART/'open/decision.json')
        controls = [opened['strongest_control']]
        eligible = [a for a in order if opened['arms'][a]['decision']=='PASS']
        subsets = [eligible] if stage=='held' and eligible else [g for g in subsets if set(g)<=set(eligible)]
    if stage in ('test','lvbench'):
        from gates import a3_candidate, a3_decision
        from ledger import a3_registration
        rule = verified(ART/'fitrule.json')
        selected, held = a3_candidate(ART, rule['registration'], key(rule), a3_registration())
        controls, subsets = ['C2'], [[selected['arm']]]
        if stage == 'lvbench' and (ART/'test/decision.json').exists():
            if a3_decision(ART, 'test', selected, held)['decision'] != 'PASS':
                subsets = []
    cases = []
    for arms in subsets:
        layouts = ['R8']+arms
        for c in controls if set(arms)-{'M2T-S1'} else ['R8']:
            views = layouts+([dict(C1='R2',C2='C2',C3='extra')[c]] if c!='R8' else [])
            seconds = sum(times.get(v,times['M2-S1']) for v in views)*n
            cases.append(dict(arms=arms,control=c,forwards=len(views)*n,reader_gpu_h=round(seconds/3600,4)))
    def bounds(k):
        values = [case[k] for case in cases] or [0]
        return [min(values),max(values)]
    result = dict(stage=stage,questions=questions,shifts_per_arm=n,logical_forwards=bounds('forwards'),
                fresh_forward_upper=bounds('forwards')[1],reader_gpu_h=bounds('reader_gpu_h'),cases=cases,
                feature_gpu_h=.1425 if stage=='lvbench' and cases else 0,skipped_if_no_passer=True)
    if stage in ('test','lvbench'):
        from gates import a3_disclosure
        result.update(a3_disclosure(held), requires_test_pass=(stage == 'lvbench'))
    return result
