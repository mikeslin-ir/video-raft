"""Question-weighted means and paired video-cluster percentile intervals."""
from collections import defaultdict
from contextlib import closing
import sqlite3
import numpy as np
from paths import *
from render import CFG, Cell, cells
from run_cells import folder

def bootstrap(a,b,uids):
    us = sorted(set(uids)&a.keys()&b.keys())
    if not us:
        return None
    by_video = defaultdict(list)
    for u in us:
        x,y = a[u],b[u]
        assert x['video_id']==y['video_id']
        by_video[x['video_id']].append([100*(int(x['correct'])-int(y['correct'])), x['logp_gold']-y['logp_gold'],
            np.nan if None in (x['gold_hit'],y['gold_hit']) else 100*(int(x['gold_hit'])-int(y['gold_hit']))])
    groups = [np.array(by_video[v]) for v in sorted(by_video)]
    totals = np.stack([np.nansum(g,axis=0) for g in groups])
    counts = np.stack([np.isfinite(g).sum(0) for g in groups])
    rng = np.random.default_rng(CFG['seed'])
    draws = []
    for start in range(0,CFG['bootstrap'],100):
        ids = rng.integers(len(groups), size=(min(100,CFG['bootstrap']-start),len(groups)))
        den = counts[ids].sum(1)
        draws.append(np.divide(totals[ids].sum(1),den,out=np.full(den.shape,np.nan),where=den>0))
    delta = totals.sum(0)/np.maximum(1,counts.sum(0))
    lo,hi = np.nanpercentile(np.concatenate(draws),[2.5,97.5],axis=0)
    return dict(n=len(us),videos=len(groups),delta=delta,lo=lo,hi=hi)

def metric(rows):
    records = list(rows)
    if not records:
        return '     0        -          -           -'
    hits = [r['gold_hit'] for r in records if r['gold_hit'] is not None]
    return (f"{len(records):6} {100*np.mean([r['correct'] for r in records]):8.3f}"
            f" {np.mean([r['logp_gold'] for r in records]):10.5f} {sum(hits):5}/{len(hits):<5}")

def normalize(r,letter,gold):
    d = r.get('letter_logprobs')
    acc = max(d,key=d.get)==r['gold_answer'] if letter else r['correct']
    return dict(video_id=r['video_id'],correct=acc,logp_gold=r['logp_gold'],gold_hit=gold)

def archive_cg(letter):
    from candidates import CFG
    refs = {}
    truth = {u:set(r['gold_evidence_ids']) for u,r in indexed(SPLIT/'inputs/test-top8.jsonl').items()}
    for clip,view in [('retriever','top8'),('gold','gold-V0')]:
        p = SPLIT/'inputs/eval-results/test/nb-s42'/view/'predictions.jsonl'
        assert sha(p)==read(NB/'runs/test/nb-s42'/view/'complete.json')['predictions']
        refs[clip+'/even'] = {r['uid']:normalize(r,letter,bool(set(r['evidence_order'])&truth[r['uid']])) for r in rows(p)}
    if not letter:
        assert sum(r['correct'] for r in refs['retriever/even'].values())==425
    extra = {}
    if letter:
        with closing(sqlite3.connect((E_DIR/'scores.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            for key,value in db.execute("""SELECT k,v FROM scores WHERE k LIKE '["eval",%' OR k LIKE '["control",%'"""):
                mode,u,order,clips,fp,adapter = json.loads(key)
                r = json.loads(value)
                if u in truth and adapter==CFG['adapter_sha256']:
                    extra[mode,u,tuple(clips),r['view']] = r
    for src in ('retriever','E'):
        for mode,stage,view in [('even','even','even-top8'),('simtopk','SigLIP','simtopk-top8'),('f1-const','F1','fs-top8')]:
            grid = read(E_DIR/'test'/f'{src}-{mode}.json')
            name = ('E (arm C)' if src=='E' else 'E-study control')+'/'+stage
            records = {}
            for u,r in grid.items():
                if letter:
                    cache_mode = 'control' if src=='retriever' and mode=='even' else 'eval'
                    detail = extra[cache_mode,u,tuple(sorted(r['clips'])),view]
                    assert r['logp_gold']==detail['logp_gold'] and r['prediction']==detail['prediction']
                    r = normalize(detail,True,r['gold_hit'])
                records[u] = r
            refs[name] = records
    for pool in ('top8','gold'):
        for stage in ('fs','f0','simtopk','even'):
            p = F_DIR/'siglip/predictions'/F_ID/'test'/f'{stage}-{pool}.json'
            if p.exists():
                refs[f'frame archive {pool}/{stage}'] = {
                    r['uid']:normalize(r,letter,bool(set(r['evidence_order'])&truth[r['uid']])) for r in read(p)}
    assert all(set(r)==truth.keys() for r in refs.values())
    return refs

def baseline2(view,model,letter):
    base = ART.parent/'baseline2_20261128/runs/lv'/model/view
    receipt = base/'complete.json'
    if not receipt.is_file():
        return None
    p = base/'predictions.jsonl'
    assert sha(p)==read(receipt)['predictions']
    gold = indexed(D2)
    return {r['uid']:normalize(r,letter,bool(set(r['evidence_order'])&{e['clip_id'] for e in gold[r['uid']]['evidence']})
                               if r['uid'] in gold else None) for r in rows(p)}

def interval(x,i):
    return f"{x['delta'][i]:+7.3f} [{x['lo'][i]:+7.3f},{x['hi'][i]:+7.3f}]"

def add_pair(lines,label,a,b,uids):
    x = bootstrap(a,b,uids)
    if x:
        lines.append(f"{label:<32} {x['n']:4} {x['videos']:3}  "+'  '.join(interval(x,i) for i in range(3)))
    else:
        lines.append(f'{label:<32}      0 shared UIDs')

def report(root,plan,mode,fixture=False,pending=False):
    letter = mode=="letter_only"
    results = {}
    for c in plan:
        out = folder(root,mode,c)
        if pending:
            continue
        p = out/'predictions.jsonl'
        rec = read(out/'complete.json')
        assert sha(p)==rec['predictions'] and sha(out/'identity.json')==rec['identity']
        results[c] = indexed(p)
        assert len(results[c])==rec['n']==(8 if fixture else 922 if c.bench=='cg' else 1549)
    title = 'CPU fixture with fake predictions' if fixture else 'Evidence budgets and LVBench transfer'
    lines = [f'# {title}', '', 'Accuracy uses '+('conditional-letter argmax.' if letter else 'the V0 grammar answer.'),
             'Mean log p uses the conditional gold-letter distribution. Hit counts use questions with a gold reference.',
             'Paired intervals resample videos 5,000 times with seed 42. Questions retain equal weight.',
             'CG frame sweep uses F1 with rank fixed at 4. The archived frame-study fs cell used real ranks.',
             'E uses arm C at every k. E-free uses unrestricted score top-k.','']
    if (ART/'acceptance/metrics.json').is_file():
        cpu = read(ART/'acceptance/metrics.json')
        lines += [f"Arm C reproduces {cpu['arm_c_matches']}/922 archived CG selections at k=8.",'']
    audit_path = ART/'integrity/fix1-comparison.json'
    if audit_path.is_file():
        audit = read(audit_path)
        lines += [f"Protected hash comparison covered {audit['after']:,} entries with {len(audit['changed'])} differences. "
                  "The running baseline2 artifact directory was excluded.",'']
    if not fixture:
        lines += ["The installed vLLM 0.11.2 worker applies the grammar bitmask before computing raw_logprobs. "
                  "The chain defaults to letter_only on this installation.", ""]
        smoke_path = ART/'acceptance/smoke.json'
        if smoke_path.exists():
            smoke = read(smoke_path)
            if 'error' in smoke:
                lines += [f"GPU 0 smoke started {smoke['workers_started']} workers. {smoke['error']} "
                          "Hardware agreement and probability comparisons are unavailable.", ""]
            else:
                lines += [f"GPU 0 smoke generated-letter agreement {smoke['generated_agreement']}/30. "
                          f"Pearson {smoke['pearson']}, maximum absolute difference {smoke['max_abs_delta']}, "
                          f"letter argmax agreement {smoke['argmax_agreement']}.", ""]
    if pending:
        lines += ['GPU solver and SigLIP stages are pending. Archived results and CPU measurements follow.','']
    labels = {r['uid']:r['s5_label'] for r in rows(SPLIT/'test.jsonl')}
    if any(c.bench=='cg' for c in plan):
        refs = archive_cg(letter)
        gold_rows = indexed(SPLIT/'inputs/test-gold-V0.jsonl')
        lines += ['## CG test','', 'Gold-V0 questions below each clip budget (922 total): '+', '.join(
            f'k={k}: {sum(len(r["evidence"])<k for r in gold_rows.values())}' for k in (1,2,4,8))+'.',
            'Gold-clue-m uses the per-clip clue-bound rule, with V0 fallback when a clip has zero in-clue frames.','']
        if (ART/'acceptance/metrics.json').is_file():
            counts = cpu['cg_hit']
            lines += ['CPU clip selection on 922 questions.', '', '```text', 'k    retriever    E    E-free    gold']
            for k,v in counts.items():
                lines.append(f"{k:>2}   {v['retriever']:>9}  {v['E']:>3}    {v['E-free']:>6}   {v['gold']:>4}")
            lines += ['', 'k    E minus retriever hit pp (95% CI)    E-free minus retriever hit pp (95% CI)']
            for k,diffs in cpu['cg_hit_difference_pp'].items():
                intervals = [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d,lo,hi in
                             (diffs['E minus retriever'],diffs['E-free minus retriever'])]
                lines.append(f"{k:>2}   {intervals[0]:<35} {intervals[1]}")
            lines += ['```','']
        for subset in ('all','clean','failed_supporting','failed_outside'):
            us = [u for u,v in labels.items() if subset=='all' or v==subset]
            lines.extend([f'### {subset}','','```text',
                          'source / frame / budget                    n    acc %   mean log p   gold hits/n'])
            for c,rec in results.items():
                if c.bench=='cg':
                    lines.append(f'{c.name:<38} '+metric(rec[u] for u in us if u in rec))
            for name,rec in refs.items():
                lines.append(f'{"archive k8/m6 "+name:<38} '+metric(rec[u] for u in us))
            lines += ['','k   headroom: gold - retriever (pp, 95% CI)    selector: E - retriever (pp, 95% CI)']
            for k in (1,2,4,8):
                if k==8:
                    gold,e,b = (refs[v] for v in ('gold/even','E (arm C)/even','retriever/even'))
                elif pending:
                    lines.append(f'{k:<3} pending                                    pending')
                    continue
                else:
                    gold,e,b = (results[Cell('cg',src,'even',k,6)] for src in ('gold','E','retriever'))
                control = refs['E-study control/even'] if k==8 else b
                h,g = bootstrap(gold,b,us),bootstrap(e,control,us)
                if h and g:
                    lines.append(f'{k:<3} {interval(h,0):<42} {interval(g,0)}'+('  archived arm C vs E-study control' if k==8 else ''))
            lines += ['','paired contrast                     n vid     accuracy pp (95% CI)      mean log p (95% CI)      hit pp (95% CI)']
            for c,rec in results.items():
                if c.bench!='cg' or c.frames=='clue' or (c.clips=='retriever' and c.frames=='even'):
                    continue
                base = Cell('cg','retriever','even',c.k,c.m)
                add_pair(lines,f'{c.clips}/{c.frames} - ret/even k{c.k} m{c.m}',rec,results[base],us)
            lines += ['```','']
    if any(c.bench=='lv' for c in plan):
        lines += ['## LVBench','', 'UID 3925 has no D2 oracle. Accuracy includes it. D2 comparisons pair the 1,548 shared UIDs.',
                  'The old D4-LV V0 archive used a different adapter. Request parity is recorded in the CPU acceptance log.','',
                  '```text','cell                                       n    acc %   mean log p   gold hits/n']
        if (ART/'lv/candidates.json').exists():
            prep = read(ART/'lv/candidates.json')
            q = read(ART/'lv/queries.json')
            lines.append(f"Queries: {1549-len(q['missing'])} archived, {len(q['missing'])} CPU encodings ({q['cpu_seconds']:.1f} s)")
            lines.append(f"Raw first-eight set/order differences: {len(prep['raw_set_mismatches'])}/{len(prep['raw_order_mismatches'])}; maximum original-score difference {prep['max_score_delta']:.7f}")
            lines.append(f"Published ordered-prefix mismatches: {prep['published_mismatches']}/1549 after pinning D4 IDs and scores.")
            lines.append(f"SigLIP inventory: {prep['clips']} clips, {prep['frames']} saved frames, 1549 question/options texts.")
        if (ART/'acceptance/metrics.json').exists():
            cpu = read(ART/'acceptance/metrics.json')
            lines.append("CPU D2 gold-hit@8  "+", ".join(f"{k} {v}/1548" for k,v in cpu['lv_hit'].items()))
            for label,(delta,lo,hi) in cpu['lv_hit_difference_pp'].items():
                lines.append(f'{label} hit difference {delta:+.3f} pp [{lo:+.3f}, {hi:+.3f}]')
        for c,rec in results.items():
            if c.bench=='lv':
                lines.append(f'{c.name:<38} '+metric(rec.values()))
        for model in sorted({c.model for c in plan if c.bench=='lv'}):
            ret = results.get(Cell('lv','retriever','even',8,6,model),{})
            lines += ['',f'{model} paired contrasts               n vid     accuracy pp (95% CI)      mean log p (95% CI)      hit pp (95% CI)']
            for stage in ('even','F1','SigLIP'):
                a,b = (results.get(Cell('lv',s,stage,8,6,model)) for s in ('E','retriever'))
                if a and b:
                    add_pair(lines,'E - retriever / '+stage,a,b,a)
            for src in ('retriever','E','E-free'):
                b = results.get(Cell('lv',src,'even',8,6,model))
                for stage in ('F1','SigLIP'):
                    a = results.get(Cell('lv',src,stage,8,6,model))
                    if a and b:
                        add_pair(lines,stage+' - even / '+src,a,b,a)
            old = {view:None if fixture or pending else baseline2(view,model,letter) for view in ('retrieved','gold')}
            for view,r in old.items():
                lines.append(f"baseline2 {view:<25} "+(metric(r.values()) if r else 'pending'))
            if old['retrieved'] and ret and not fixture:
                add_pair(lines,'fresh - baseline2 retrieved',ret,old['retrieved'],ret)
            if all(old.values()):
                add_pair(lines,'baseline2 D2 - retrieved',old['gold'],old['retrieved'],old['gold'])
        lines += ['```','']
    budget_path = ART/'budget.json'
    if budget_path.exists():
        budget = read(budget_path)
        lines += ['## Estimated GPU-hours','','```text','stage                            one_pass    two_pass    letter_only']
        for key,cost in budget['stages'].items():
            lines.append(f"{key:<32}{cost['one_pass']:8.2f} {cost['two_pass']:11.2f} {cost['letter_only']:14.2f}")
        lines += ['```','',f"Estimated two-GPU wall time for {mode} is {budget['wall_hours_two_gpus'][mode]:.2f} hours.",'']
    path = root/mode/'REPORT.md' if not pending else root/'REPORT.md'
    with atomic(path) as p:
        p.write_text('\n'.join(lines)+'\n')
    return path
