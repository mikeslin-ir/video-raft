"""Two-card smoke with isolated blinded predictions, diagnostics and receipts."""
from context_z import ART, check, signed, verified
from evaluation_z import costs, phase, stage_costs
from gates import prediction_only
from layouts import build
from method import leaders, predict, zoom_pair
from smoke_data import cohorts,data_for
from smoke_probe import probe

def merged_plan(populations,arms,pairs=None):
    questions,clips = {},{}
    for stage,data in populations.items():
        plan = build(data,arms[stage],pairs[stage] if pairs else None)
        questions.update({stage+'/'+u:q for u,q in plan['questions'].items()})
        for c,clip in plan['clips'].items():
            check(clips.setdefault(c,clip)==clip,'Conflicting clip metadata '+c)
    return dict(questions=questions,clips=clips)

def run_smoke(cards):
    from runtime_z import hardware
    root = ART/'smoke'
    if (root/'report.json').exists():
        return verified(root/'report.json')
    check(set(cards)=={0,1} and all(hardware().clear(c) for c in cards),
          'Smoke requires idle physical GPUs 0 and 1 for the worker-loss check')
    samples = cohorts()
    populations = {'fit':data_for('fit',samples['fit'],cards)}
    with prediction_only() as audit:
        for stage in ('held','test','lvbench'):
            populations[stage] = data_for(stage,samples[stage],cards)
        base = merged_plan(populations,dict.fromkeys(populations,['R8']))
        rows = phase('smoke','base',base,cards)
        parity = probe(base,verified(root/'base/requests.json'),cards)
        pairs = {}
        for stage,data in populations.items():
            pairs[stage] = {}
            for u in data['rows']:
                row = rows[stage+'/'+u]
                a,b = row['leaders'] = leaders(row['reads']['R8'])
                pairs[stage][u] = zoom_pair(data['bank'][u][1],data['s1'][u],a,b)
        arms = dict.fromkeys(populations,['zoom'])
        arms['fit'] = ['zoom','R2','extra']
        followup = phase('smoke','followup',merged_plan(populations,arms,pairs),cards)
        timing = phase('smoke','timing',merged_plan({'fit':populations['fit']},
                        {'fit':['C2','M2-S1','M2-G2']}),cards)
        for source in (followup,timing):
            for u,row in source.items():
                for field in ('reads','resources'):
                    rows[u][field].update(row[field])
        for row in rows.values():
            row['costs'] = costs(row['resources'])
        for stage in ('held','test','lvbench'):
            # The calibrated router is fitted after smoke. Exercise its production
            # decision with fixed coefficients using only the zoom log-odds.
            rule = dict(coef=[0.,1.],intercept=0.)
            predictions = {u:predict(rows[stage+'/'+u],rule)[0] for u in samples[stage]}
            signed(root/stage/'predictions.json',predictions)
        check(audit['public_projections']==['held','test','lvbench'],'Missing public projections')
    timings = {}
    for a in ('C2','M2-S1'):
        arm = [r['resources'][a] for r in timing.values()]
        count = sum(v['fresh'] for v in arm)
        check(count>0,'Missing singleton timing for '+a)
        timings[a] = sum(v['seconds'] for v in arm)/count
    signed(root/'timing.json',timings)
    fit = {}
    for u in samples['fit']:
        row = rows['fit/'+u]
        row['pair_ranks'] = [i+1 for i in pairs['fit'][u]]
        row['pair_clips'] = [populations['fit']['ids'][u][i] for i in pairs['fit'][u]]
        src = populations['fit']['rows'][u]
        row['video'],row['options'] = src['video_id'],sorted(src['options'])
        row['gold'] = row['options'].index(src['answer'])
        row['gold_in_top2'] = row['gold'] in row['leaders']
        row['pair_clue_hit'] = bool(set(populations['fit']['clues'][u]).intersection(pairs['fit'][u]))
        fit[u] = row
    signed(root/'reads.json',fit)
    report = stage_costs('smoke',['base','followup','timing'],rows)
    # Deliberate parity replays do their own physical work in three independent runs.
    report['physical_with_replays'] = {k:v+sum(p[k] for p in parity['physical'].values())
                                       for k,v in report['physical'].items()}
    report.update(questions=sum(map(len,samples.values())),option_counts=samples,timing=timings,
                  label_audit=audit,parity=parity,encoders=verified(root/'lvbench/encoders.json'),
                  worker_loss=verified(root/'lvbench/lost.json'),requeue=verified(root/'lvbench/recovered.json'))
    return signed(root/'report.json',report)
