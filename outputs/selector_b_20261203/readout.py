"""Production rotations for open QA, two independent rotation sets for S3."""
from statistics import mean
from paths_b import *
from reader_plan import archives
from dispatch import verified
from scoring import teacher
import records

s1=module_at(S1CODE/'analyze.py')

def collect(run,plan,requests,identity,stage):
    from reader_plan import rotation_set
    scores={}
    for u,q in plan['questions'].items():
        row=q['row']
        ks=rotation_set(stage,len(row['options']))
        scores[u]={}
        for a,v in q['views'].items():
            cells=[verified(run,identity,u,k,a,plan,requests) for k in ks]
            if stage in ('open','g8'):
                score=s1.outcome(row,cells)
            else:
                score=teacher(row,cells,ks)
                score.update(visual=v['visual_tokens'],total=mean(c['tokens'] for c in cells))
            score['forward_seconds']=sum(c.get('seconds',0) for c in cells)
            scores[u][a]=score
    return scores

def choose(arms):
    clue,replay=arms['clue'],arms['replay']
    return 'replay' if replay['correct']>=clue['correct'] and replay['gold_logp']>clue['gold_logp'] else 'clue'

def open_metrics(stage,scores,plan):
    from reader_plan import rotation_set
    refs={'S1':'NEW-mixed','R2-mixed':'R2-mixed','R8':'R8'} if stage=='open' else {
        'G2-control':'G2-control','G2-mixed':'G2-mixed','R8':'R8'}
    run,archive_id,old,requests=archives()[0]
    design=archived_input('manifest.json')['questions']
    pools=read(ART/'open.json')
    rows=[]
    strata={}
    learned=list(next(iter(scores.values())))
    for u,s in scores.items():
        row=old['questions'][u]['row']
        hits={pools[u]['ids'][j-1] for j in design[u]['clue_ranks']}
        item=dict(video=row['video_id'],scores=dict(s))
        for ref,arm in refs.items():
            cells=[verified(run,archive_id,u,k,arm,old,requests) for k in shifts(len(row['options']))]
            item['scores'][ref]=s1.outcome(row,cells)
            for a in learned:
                flags=(bool(hits.intersection(plan['questions'][u]['views'][a]['clips'])),
                       bool(hits.intersection(old['questions'][u]['views'][arm]['clips'])))
                group={(True,False):'gained-hit',(False,True):'lost-hit',(True,True):'both-hit',(False,False):'neither-hit'}[flags]
                sub=strata.setdefault(a+'/'+ref,{}).setdefault(group,dict(questions=0,fixes=0,breaks=0))
                d=s[a]['correct']-item['scores'][ref]['correct']
                sub['questions']+=1
                sub['fixes']+=int(d==1)
                sub['breaks']+=int(d==-1)
        rows.append(item)
    summaries={a:s1.summary([q['scores'][a] for q in rows]) for a in rows[0]['scores']}
    expected=dict(S1=120,**{'R2-mixed':106,'R8':107,'G2-control':115,'G2-mixed':131})
    require(len(rows)==231 and all(summaries[a]['correct']==expected[a] for a in refs),'Baseline drift')
    comparisons=[s1.contrast(rows,a,b) for a in learned for b in refs]
    if stage=='open':
        comparisons.append(s1.contrast(rows,'replay','clue'))
    for c in comparisons:
        c['discordant_video_count']=len(c['discordant_videos'])
    return dict(arms=summaries,contrasts=comparisons,first_clue=strata,
                new_reader_gpu_seconds=sum(r[a]['forward_seconds'] for r in scores.values() for a in learned))

def report(stage,scores,plan):
    m=open_metrics(stage,scores,plan)
    run=ART/stage
    title='S2 open decision' if stage=='open' else 'G8 open comparison'
    lines=['# '+title,s1.arm_table(m['arms'],231),s1.contrast_table(m['contrasts']),
           f"New reader forwards used {m['new_reader_gpu_seconds']:.1f} GPU-seconds. First-clue strata are in metrics.json."]
    if stage=='open':
        choice=choose(m['arms'])
        m['selector_timing']=read(ART/'s2/timing.json')
        timing=m['selector_timing']
        lines.append(f"Open feature extraction on a cold cache used {timing['cold_open_feature_seconds']:.1f} GPU-seconds. "
                     f"Selector inference on cached features used {timing['warm_open_selector_seconds']['clue']:.1f} "
                     f"GPU-seconds for clue and {timing['warm_open_selector_seconds']['replay']:.1f} for replay.")
        locked_json(run/'decision.json',dict(selected=choice,registration=sha(ART/'freeze.json'),
                    picks=sha(ART/'s2/picks-freeze.json'),reader=sha(run/'freeze.json')))
        lines.insert(1,'Selected checkpoint for S3: '+choice+'.')
    locked_json(run/'metrics.json',m)
    atomic(run/'REPORT.md','\n\n'.join(lines)+'\n')
