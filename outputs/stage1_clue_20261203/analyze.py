"""Stage 1 QA decision from all frozen rotations or a CPU-only pending report."""
import argparse
from collections import defaultdict
from statistics import mean
from stage import ART, ARMS, BASELINES, DENSITY, atomic, cpu_only, module_at, read, save, shifts
from dispatch import frozen, inputs, population, verified

archive_analysis = module_at(DENSITY/'analyze.py')
outcome, interval, table = archive_analysis.outcome, archive_analysis.interval, archive_analysis.table

def contrast(rows,arm,reference):
    videos = [q['video'] for q in rows]
    scores = [(q['scores'][arm],q['scores'][reference]) for q in rows]
    d = [a['correct']-b['correct'] for a,b in scores]
    lp = [a['gold_logp']-b['gold_logp'] for a,b in scores]
    return dict(arm=arm,reference=reference,fixes=d.count(1),breaks=d.count(-1),net=sum(d),
                delta_qa=mean(d),qa_ci=interval(d,videos),delta_logp=mean(lp),logp_ci=interval(lp,videos),
                discordant_videos=sorted({v for v,delta in zip(videos,d) if delta}))

def summary(scores):
    return dict(correct=sum(s['correct'] for s in scores),accuracy=mean(s['correct'] for s in scores),
                **{k:mean(s[k] for s in scores) for k in ('gold_logp','visual','total')})

def evaluate(rows):
    arms = {a:summary([q['scores'][a] for q in rows]) for a in ARMS}
    contrasts = [contrast(rows,a,b) for b in ('R2-mixed','R8') for a in ARMS]
    primary = next(c for c in contrasts if (c['arm'],c['reference'])==('NEW-mixed','R2-mixed'))
    checks = dict(net_at_least_five=primary['net']>=5,
                  higher_logp=arms['NEW-mixed']['gold_logp']>arms['R2-mixed']['gold_logp'],
                  matches_or_beats_E1=arms['NEW-mixed']['correct']>=arms['E1-mixed']['correct'])
    strata = {}
    for flags,name in [((True,False),'gained-hit'),((False,True),'lost-hit'),
                       ((True,True),'both-hit'),((False,False),'neither-hit')]:
        deltas = [q['scores']['NEW-mixed']['correct']-q['scores']['R2-mixed']['correct']
                  for q in rows if (q['new_hit'],q['retrieval_hit'])==flags]
        strata[name] = dict(n=len(deltas),fixes=deltas.count(1),breaks=deltas.count(-1),net=sum(deltas))
    return dict(n=len(rows),arms=arms,contrasts=contrasts,density=contrast(rows,'NEW-mixed','NEW-control'),
                strata=strata,checks=checks,decision='PASS' if all(checks.values()) else 'FAIL')

def arm_table(arms,n):
    return table(['Arm','Correct','Accuracy','Mean gold log p','Mean visual tokens','Mean total tokens'],
                 ([a,f"{v['correct']}/{n}",f"{v['accuracy']:.2%}",f"{v['gold_logp']:.5f}",
                   f"{v['visual']:.1f}",f"{v['total']:.1f}"] for a,v in arms.items()))

def contrast_table(contrasts):
    def ci(values,factor):
        return ' to '.join(f'{factor*v:+.3f}' for v in values)
    return table(['Arm','Reference','Fixes','Breaks','Net','Discordant videos','Δ QA (pp)','95% CI (pp)',
                  'Δ gold log p','95% CI (log p)'],
                 ([c['arm'],c['reference'],c['fixes'],c['breaks'],c['net'],len(c['discordant_videos']),
                   f"{100*c['delta_qa']:+.2f}",ci(c['qa_ci'],100),f"{c['delta_logp']:+.5f}",
                   ci(c['logp_ci'],1)] for c in contrasts))

def markdown(m):
    checks = ', '.join(f"{k.replace('_',' ')} = {v}" for k,v in m['checks'].items())
    lines = ['# Stage 1 clue selector',f"**Decision — {m['decision']}.** {checks}.",
             arm_table(m['arms'],m['n']),'## Paired comparisons',
             'Intervals resample whole videos with replacement and weight questions equally '
             '(5,000 draws, seed 42). A discordant video has at least one fix or break. '
             'The video IDs are listed by contrast in stage1/metrics.json.',
             contrast_table(m['contrasts']),'## Density effect on the same NEW pair',
             contrast_table([m['density']]),'## First-clue strata for NEW-mixed against R2-mixed',
             table(['Stratum','Questions','Fixes','Breaks','Net'],
                   ([name,*[s[k] for k in ('n','fixes','breaks','net')]] for name,s in m['strata'].items()))]
    return '\n\n'.join(lines)+'\n'

def pending(plan,requests):
    refs = read(ART/'reuse.json')
    summaries = {}
    for arm in BASELINES:
        scores = []
        for u,q in plan['questions'].items():
            cells = []
            for k in shifts(len(q['row']['options'])):
                cell = requests[u][arm][str(k)]
                cells.append(dict(k=k,aligned=refs[u][str(k)][cell['hash']]['aligned'],
                                  tokens=cell['tokens'],visual_tokens=q['views'][arm]['visual_tokens']))
            scores.append(outcome(q['row'],cells))
        summaries[arm] = summary(scores)
    budgets = []
    for arm in ARMS:
        visual = mean(q['views'][arm]['visual_tokens'] for q in plan['questions'].values())
        total = mean(mean(c['tokens'] for c in arms[arm].values()) for arms in requests.values())
        budgets.append([arm,f'{visual:.1f}',f'{total:.1f}'])
    return '\n\n'.join(['# Stage 1 clue selector','**Decision pending.** The learned arms need reader scores. '
            'NEW-mixed passes with at least five net fixes over R2-mixed, higher mean gold log p than '
            'R2-mixed, and at least as many correct answers as E1-mixed.',
            '## Verified density-screen results',arm_table(summaries,len(requests)),
            '## Frozen input budgets',table(['Arm','Mean visual tokens','Mean total tokens'],budgets)])+'\n'

def report(run,stage,identity,plan,requests):
    rows = []
    timing = defaultdict(list)
    for u in population(plan,stage):
        q = plan['questions'][u]
        scores = {}
        for arm in ARMS:
            cells = [verified(run,identity,u,k,arm,plan,requests) for k in shifts(len(q['row']['options']))]
            scores[arm] = outcome(q['row'],cells)
            for c in cells:
                if 'reused' not in c:
                    timing[arm,c['gpu']].append(c['seconds'])
        rows.append(dict(video=q['row']['video_id'],new_hit=q['new_hit'],retrieval_hit=q['retrieval_hit'],scores=scores))
    if stage=='timing':
        md = '# Stage 1 timing\n\n'+table(['Arm','PCI GPU','Forwards','Mean seconds','Total seconds'],
                ([arm,card,len(s),f'{mean(s):.3f}',f'{sum(s):.1f}'] for (arm,card),s in sorted(timing.items())))+'\n'
    else:
        metrics = evaluate(rows)
        md = markdown(metrics)
        save(run/'metrics.json',metrics)
        atomic(ART/'REPORT.md',md)
    atomic(run/'REPORT.md',md)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('stage1','timing','pending'),default='stage1',nargs='?')
    stage = parser.parse_args().stage
    cpu_only()
    identity = frozen()
    plan,requests = inputs()
    if stage=='pending':
        if not (ART/'stage1/metrics.json').exists():
            atomic(ART/'REPORT.md',pending(plan,requests))
    else:
        report(ART/stage,stage,identity,plan,requests)
