"""Paired screen analysis or timing-only summary, from complete production rotations."""
import argparse
import itertools
import math
from collections import defaultdict
from statistics import mean
import numpy as np
from shared import ART, atomic, cpu_only, read, require, save, shifts
from dispatch import frozen, inputs, population, verified
from density import ARMS,DENSITIES

def outcome(row, cells):
    labels = sorted(row['options'])
    require([c['k'] for c in cells]==shifts(len(labels)), 'Incomplete production rotation')
    # Use pilot addition order, renormalization and first-label tie break.
    averaged = [sum(col)/len(cells) for col in zip(*(c['aligned'] for c in cells),strict=True)]
    require(len(averaged)==len(labels) and all(map(math.isfinite,averaged)), 'Invalid aligned scores')
    winner = max(range(len(labels)),key=averaged.__getitem__)
    z = averaged[winner]+math.log(sum(math.exp(x-averaged[winner]) for x in averaged))
    return dict(correct=int(labels[winner]==row['answer']), gold_logp=averaged[labels.index(row['answer'])]-z,
                visual=mean(c['visual_tokens'] for c in cells),total=mean(c['tokens'] for c in cells))

def clusters(values,videos):
    grouped = defaultdict(list)
    for value,video in zip(values,videos,strict=True):
        grouped[video].append(value)
    groups = [grouped[v] for v in sorted(grouped)]
    return np.array([sum(g) for g in groups]),np.array([len(g) for g in groups])

def interval(values,videos):
    sums,counts = clusters(values,videos)
    ix = np.random.default_rng(42).integers(len(sums),size=(5000,len(sums)))
    return np.percentile(sums[ix].sum(1)/counts[ix].sum(1),[2.5,97.5]).tolist()

def paired_p(values,videos):
    sums,_ = clusters(values,videos)
    sums = sums[sums!=0]
    observed = abs(sum(sums))
    if not observed:
        return 1.
    if len(sums)<=16:
        extreme = sum(abs(sum(s*v for s,v in zip(signs,sums)))>=observed
                      for signs in itertools.product((-1,1),repeat=len(sums)))
        return float(extreme/2**len(sums))
    signs = np.random.default_rng(42).choice([-1,1],size=(50000,len(sums)))
    return float((1+np.sum(abs(signs@sums)>=observed))/50001)

def holm(p):
    result, floor = {},0.
    for i,key in enumerate(sorted(p,key=p.get)):
        floor = max(floor,min(1.,(len(p)-i)*p[key]))
        result[key] = floor
    return result

def compare(group,source,density,primary=False):
    control = [q['scores'][source+'-control'] for q in group]
    dense = [q['scores'][source+'-'+density] for q in group]
    d = [a['correct']-b['correct'] for a,b in zip(dense,control)]
    logp = [a['gold_logp']-b['gold_logp'] for a,b in zip(dense,control)]
    videos = [q['video'] for q in group]
    result = dict(n=len(d),videos=len(set(videos)),fixes=d.count(1),breaks=d.count(-1),net=sum(d),
                  delta_accuracy=mean(d),delta_gold_logp=mean(logp),visual=mean(a['visual'] for a in dense))
    if primary:
        result.update(ci=interval(d,videos), logp_ci=interval(logp,videos))
    if primary and source=='G':
        result['p'] = paired_p(d,videos)
    return result

def groups(questions):
    yield 'Screen',questions
    diff = [q for q in questions if not q['same_pair']]
    if diff:
        yield 'Different R/G pairs',diff
    for key in ('types','domain'):
        grouped = defaultdict(list)
        for q in questions:
            for value in (q[key] if key=='types' else [q[key]]):
                grouped[value].append(q)
        for label in sorted(grouped):
            yield ('Type · ' if key=='types' else 'Domain · ')+label,grouped[label]

def evaluate(questions,rules):
    result = {}
    for name,group in groups(questions):
        arms = {}
        for arm in ARMS:
            vals = [q['scores'][arm] for q in group]
            arms[arm] = {key:mean(v[key] for v in vals) for key in ('correct','gold_logp','visual','total')}
        contrasts = {s+'-'+d:compare(group,s,d,name=='Screen') for s in ('R','G') for d in rules['priority']}
        result[name] = dict(n=len(group),arms=arms,contrasts=contrasts)
    primary = result['Screen']['contrasts']
    adjusted = holm({a:r['p'] for a,r in primary.items() if 'p' in r})
    selected = rules['fallback']
    for d in rules['priority']:
        arm = 'G-'+d
        r = primary[arm]
        r.update(holm=adjusted[arm],significant=adjusted[arm]<=.05)
        r['pass'] = r['net']>=rules['minimum_net'] and r['delta_gold_logp']>rules['minimum_mean_gold_logp_change_exclusive']
        if selected==rules['fallback'] and r['pass']:
            selected = d
    return dict(selected=selected,groups=result)

def table(headers,rows):
    def line(values):
        return '| '+' | '.join(str(v).replace('|','\\|') for v in values)+' |'
    return '\n'.join([line(headers),line(['---']*len(headers)),*(line(r) for r in rows)])

def budget_rows(plan,uids):
    for arm in ARMS:
        views = [plan['questions'][u]['views'] for u in uids]
        data = np.array([v[arm]['visual_tokens'] for v in views])
        within = sum(v[arm]['visual_tokens']*100 >= 98*v['R8']['visual_tokens'] for v in views)
        yield [arm,len(data),f'{np.mean(data):.1f}',*map(int,np.percentile(data,[0,50,100])),within,f'{100*within/len(data):.1f}%']

def budget_table(plan,uids):
    return table(['Arm','Questions','Mean visual tokens','Min','Median','Max','Within 2% of R8','Share'],budget_rows(plan,uids))

def screen_markdown(metrics,plan,uids):
    d = metrics['selected']
    n,px = DENSITIES[d]
    lines = ['# Stage 1 density screen',f'**Decision — deploy {d}, 2 × {n} frames at {px:,} px.**',
             '## Achieved visual budgets', budget_table(plan,uids)]
    for name,block in metrics['groups'].items():
        primary = name=='Screen'
        lines.extend(['## '+name,table(['Arm','Questions','Accuracy','Mean gold log p','Mean visual tokens','Mean total tokens'],
            ([a,block['n'],f"{v['correct']:.2%}",f"{v['gold_logp']:.5f}",f"{v['visual']:.1f}",f"{v['total']:.1f}"]
             for a,v in block['arms'].items()))])
        headers = ['Against own control','Q','Videos','Fixes','Breaks','Net','Δ accuracy (pp)','Δ mean gold log p']
        if primary:
            headers += ['95% CI (pp)','95% CI (log p)','Paired p','Holm p','Holm ≤ .05','Selection pass']
        rows = []
        for arm,c in block['contrasts'].items():
            row = [arm,*[c[k] for k in ('n','videos','fixes','breaks','net')],f"{100*c['delta_accuracy']:.2f}",f"{c['delta_gold_logp']:+.5f}"]
            if primary:
                row += [' to '.join(f'{v*100:.2f}' for v in c['ci']),' to '.join(f'{v:.5f}' for v in c['logp_ci'])]
                row += [f"{c['p']:.5g}",f"{c['holm']:.5g}",c['significant'],c['pass']] if 'p' in c else ['—']*4
            rows.append(row)
        lines.append(table(headers,rows))
    return '\n\n'.join(lines)+'\n'

def report(run,stage,identity,plan,requests):
    uids = population(plan,stage)
    questions, timing = [],defaultdict(list)
    for u in uids:
        q = plan['questions'][u]
        scores = {}
        for arm in ARMS:
            cells = [verified(run,identity,u,k,arm,plan,requests) for k in shifts(len(q['row']['options']))]
            scores[arm] = outcome(q['row'],cells)
            for c in cells:
                if 'reused' not in c:
                    timing[arm,c['gpu']].append(c)
        questions.append(dict(video=q['row']['video_id'],types=q['row']['question_type'],domain=q['domain'],
                              same_pair=q['same_pair'],scores=scores))
    if stage=='timing':
        rows = []
        for (arm,card), observations in sorted(timing.items()):
            seconds = [c['seconds'] for c in observations]
            peak = [max(c[key] for c in observations)/2**30 for key in ('peak_allocated','peak_reserved')]
            rows.append([arm,card,len(seconds),f'{mean(seconds):.3f}',
                         *[f'{v:.3f}' for v in np.percentile(seconds,[50,95])],
                         *[f'{v:.2f}' for v in peak]])
        lines = ['# Density timing',f'{len(uids)} screen questions per shape. Exact request reuses are excluded from latency.',
                 table(['Arm','PCI GPU','Scored shifts','Mean s/shift','p50 s','p95 s','Peak allocated GiB','Peak reserved GiB'],rows)]
        atomic(run/'REPORT.md','\n\n'.join(lines)+'\n')
    else:
        metrics = evaluate(questions,read(ART/'rules.json'))
        save(run/'metrics.json',metrics)
        md = screen_markdown(metrics,plan,uids)
        atomic(run/'REPORT.md',md)
        atomic(ART/'REPORT.md',md)

def pending(plan):
    atomic(ART/'REPORT.md','# Stage 1 density screen\n\n**Decision pending.** The CPU build is complete. '
           'The six paired accuracy contrasts and selection require screen scores.\n\n'+
           budget_table(plan,list(plan['questions']))+'\n')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('screen','timing'),default='screen',nargs='?')
    stage = parser.parse_args().stage
    cpu_only()
    report(ART/stage,stage,frozen(),*inputs())
