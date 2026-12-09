"""Paired video-cluster inference across the same questions and both training seeds."""
from collections import Counter
import numpy as np
from jobs import *
from prepare_inputs import verified_ready

SUBSETS = ('all','clean','failed_supporting','failed_outside','failed_*')

def load_results(split,group):
    result = {}
    for model in MODELS:
        for view in VIEWS[split]:
            out = folder(model,split,view)
            receipt = read(out/'complete.json')
            rc = read(out/'run_config.json')
            c = config(model,split,view)
            if c['adapter']:
                c['adapter_sha256'] = digest(Path(c['adapter'])/'adapter_model.safetensors')
            assert rc==c and read(out/'runtime.json')['vllm']=='0.11.2'
            assert receipt==dict(rows=len(group),requests=2*len(group),predictions=digest(prediction_path(model,split,view)),
                                  config=digest(out/'run_config.json'))
            records = list(rows(prediction_path(model,split,view)))
            by_uid = {r['uid']:r for r in records}
            assert len(by_uid)==len(records)==len(group) and by_uid.keys()=={q['uid'] for q in group}
            for row in rows(c['data']):
                validate(by_uid[row['uid']],row,view)
            result[model,view] = by_uid
    return result

def summarize(group,arms,views):
    if not group:
        return dict(questions=0,videos=0)
    videos = sorted({q['video_id'] for q in group})
    ids = {v:i for i,v in enumerate(videos)}
    cells = list(arms)
    sums = np.zeros((len(videos),1+len(cells)),dtype=np.int64)
    gold = Counter(q['answer'] for q in group)
    pred = {key:Counter() for key in cells}
    for q in group:
        s = sums[ids[q['video_id']]]
        s[0] += 1
        for j,k in enumerate(cells,1):
            r = arms[k][q['uid']]
            s[j] += r['correct']
            pred[k][r['prediction']] += 1
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(50):
        batch = sums[rng.integers(len(videos),size=(100,len(videos)))].sum(axis=1)
        samples.append(100*batch[:,1:]/batch[:,0,None])
    sample = np.vstack((100*sums.sum(axis=0)[1:]/len(group),*samples))
    rates = {k:sample[:,i] for i,k in enumerate(cells)}
    accuracy,tvs = {},{}
    for k in cells:
        p = pred[k]
        tvs[k] = sum(abs(p[l]-gold[l]) for l in set(p)|set(gold))/(2*len(group))
        model,view = k
        a = float(rates[k][0])
        entry = dict(correct=int(sums[:,cells.index(k)+1].sum()),accuracy_pct=a,letter_tv=tvs[k])
        if view=='blind' and model!='base':
            entry['blind_gate']='PASS' if a<=20 else 'FAIL'
        accuracy['/'.join(k)] = entry

    contrasts,spreads = {},{}
    def paired(label,a,b):
        d = a-b
        contrasts[label] = dict(delta_pp=float(d[0]),ci95_pp=np.percentile(d[1:],[2.5,97.5]).tolist())
        return float(d[0])
    for v in views:
        k,l = (m for m in MODELS[1:])
        a,b = rates[k,v],rates[l,v]
        rates['seed mean',v] = (a+b)/2
        accuracy['seed mean/'+v] = dict(accuracy_pct=float((a[0]+b[0])/2),letter_tv=(tvs[k,v]+tvs[l,v])/2,
                                seed_spread_pp=float(abs(a[0]-b[0])),letter_tv_spread=abs(tvs[k,v]-tvs[l,v]))
        for m in (*MODELS[1:],'seed mean'):
            paired(f'{m} − base / {v}',rates[m,v],rates['base',v])
        spreads[f'nb − base / {v}'] = float(abs(a[0]-b[0]))
    for v,w in [('gold-V0','top8'),('gold-clue48','gold-V0'),('gold-clue48','top8')]:
        if v not in views or w not in views:
            continue
        diffs = {}
        for m in (*MODELS,'seed mean'):
            diffs[m] = paired(f'{m} / {v} − {w}',rates[m,v],rates[m,w])
        spreads[f'{v} − {w}'] = abs(diffs['nb-s42']-diffs['nb-s43'])
    return dict(questions=len(group),videos=len(videos),accuracy=accuracy,paired=contrasts,seed_spreads_pp=spreads)

def render_results(groups):
    lines = ['## Evaluation results','',
             'Accuracy uses the constrained grammar prediction. Letter TV is half the L1 distance between predicted and gold letter frequencies. '
             'Intervals are percentile 95% CIs from 5,000 paired video-cluster bootstrap draws with seed 42. Each sampled video contributes all its questions in the subset. '
             'Seed spread is the absolute difference between the two seeds. The seed mean averages the two models on each paired draw.','']
    for name,g in groups.items():
        lines += [f"### {name} · {g['questions']} questions on {g['videos']} videos",'']
        if not g['questions']:
            lines += ['No observations.','']
            continue
        lines += ['| Model / view | Correct | Accuracy (%) | Letter TV | Blind gate (≤20%) | Seed spread (pp) | TV spread |',
                  '|---|---:|---:|---:|---|---:|---:|']
        for k,e in g['accuracy'].items():
            lines.append(f"| {k} | {e.get('correct','—')} | {e['accuracy_pct']:.2f} | {e['letter_tv']:.4f} | {e.get('blind_gate','—')} | {e.get('seed_spread_pp',float('nan')):.2f} | {e.get('letter_tv_spread',float('nan')):.4f} |".replace('nan','—'))
        lines += ['','| Paired contrast | Δ (pp) | 95% CI (pp) |','|---|---:|---:|']
        for k,e in g['paired'].items():
            lo,hi = e['ci95_pp']
            lines.append(f"| {k} | {e['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines += ['','| Contrast | Seed spread (pp) |','|---|---:|']
        lines.extend(f'| {k} | {v:.2f} |' for k,v in g['seed_spreads_pp'].items())
        lines.append('')
    return '\n'.join(lines)

def main():
    cpu_only()
    verified_ready()
    fit_receipts()
    splits = split_rows()
    summaries = {}
    for split,views in VIEWS.items():
        group = splits[split]
        labels = {r['s5_label'] for r in group}
        if labels-set(SUBSETS[1:4]):
            raise ValueError(f'{split} S5 labels await final publication: {labels}')
        arms = load_results(split,group)
        for subset in SUBSETS:
            selected = [r for r in group if subset=='all' or r['s5_label']==subset or
                        (subset=='failed_*' and r['s5_label'].startswith('failed_'))]
            summaries[split+' / '+subset] = summarize(selected,arms,views)
    save(HERE/'results.json',summaries)
    base = (HERE/'REPORT.md').read_text().split('## Evaluation results')[0].rstrip()
    atomic(HERE/'REPORT.md',base+'\n\n'+render_results(summaries)+'\n')

if __name__=='__main__':
    main()
