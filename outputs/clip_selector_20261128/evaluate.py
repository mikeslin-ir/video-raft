"""Original-order comparisons and paired video-cluster intervals."""
import json
from control import gate, control_summary
import numpy as np
import torch
from envstudy import SPLIT, read, save, questions
from features32 import Data
from fit import selected_sets, trained_model, adapter_path
from frames import FrameStage
from reward import Request

BASELINE = 'retriever/even'
BANDS = ('1-8','9-16','17-32','>32')


def band(gold):
    first = next((i for i,x in enumerate(gold,1) if x),33)
    return next((b for b,k in zip(BANDS,(8,16,32,33)) if first<=k))


def evaluation_stages(cfg):
    learned = cfg['frame_stage']
    if learned not in ('f1-const','f1-norank'):
        raise ValueError('Six-cell evaluation requires a learned frame_stage')
    return ('even','simtopk',learned)


def evaluate(out,cfg,cache,smoke=False):
    data = Data('test')
    model = trained_model(data,cfg,cfg['arm'],cfg['seed'])
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True)['state'])
    uids = data.uids[:8] if smoke else data.uids
    picks = selected_sets(model,data,cfg['arm'],range(len(uids)))
    rows = questions('test')
    stages = evaluation_stages(cfg)
    checkpoints = {}
    training_stage = cache.stage
    for stage in stages:
        cache.stage = training_stage if stage==training_stage.name else FrameStage(stage)
        for policy in ('retriever','E'):
            requests = []
            for i,u in enumerate(uids):
                ids = data.ids[i][:8] if policy=='retriever' else picks[u]
                requests.append(Request('test',u,''.join(sorted(rows[u]['options'])),ids,adapter_path(cfg)))
            cell = policy+'/'+stage
            checkpoints[cell] = cache.stage.weights
            values = cache.fetch(requests,'control' if cell==BASELINE else 'eval')
            if cell==BASELINE and len({v['uid'] for v in values})!=len(requests):
                raise ValueError('Duplicate UIDs in fresh retriever/even predictions')
            records = {}
            for i,(req,v) in enumerate(zip(requests,values,strict=True)):
                r = rows[req.uid]
                records[req.uid] = dict(uid=req.uid,video_id=r['video_id'],correct=v['prediction']==r['answer'],
                                        prediction=v['prediction'],logp_gold=v['logp_gold'],clips=req.clips,
                                        gold_hit=bool(set(req.clips).intersection(r['gold_evidence_ids'])),
                                        band=band(data.gold[i].tolist()))
                if cell==BASELINE:
                    if req.uid!=v['uid']:
                        raise ValueError('Control solver returned an unexpected UID')
                    records[req.uid]['inputs'] = v['inputs']
            save(out/'test'/f'{policy}-{stage}.json',records)
            if cell==BASELINE:
                gate(records,out,uids if smoke else None)
    cache.stage = training_stage
    save(out/'eval.json',dict(n=len(uids),cells=len(checkpoints),stages=stages,frame_checkpoint_sha256=checkpoints))


def summarize(uids,cells):
    base = cells[BASELINE]
    videos = sorted({base[u]['video_id'] for u in uids})
    pairs = [(cell,BASELINE) for cell in cells]
    pairs.extend((cell,'retriever/'+cell.split('/')[1]) for cell in cells
                 if cell.startswith('E/') and cell!='E/even')
    if not videos:
        return dict(n=0,videos=0,cells={},contrasts={})
    indices = {v:i for i,v in enumerate(videos)}
    counts = np.zeros(len(videos))
    values = np.zeros((len(videos),len(cells),3))
    for u in uids:
        i = indices[base[u]['video_id']]
        counts[i] += 1
        for j,cell in enumerate(cells.values()):
            r = cell[u]
            values[i,j] += (100*r['correct'],r['logp_gold'],100*r['gold_hit'])
    mean = values.sum(0)/len(uids)
    first, second = ([list(cells).index(pair[k]) for pair in pairs] for k in (0,1))
    diff = values[:,first]-values[:,second]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        ids = rng.integers(len(videos),size=(100,len(videos)))
        draws.append(diff[ids].sum(1)/counts[ids].sum(1)[:,None,None])
    ci = np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
    delta = mean[first]-mean[second]
    contrasts = {f'{a} minus {b}':dict(delta=delta[j].tolist(),lo=ci[0,j].tolist(),hi=ci[1,j].tolist())
                 for j,(a,b) in enumerate(pairs)}
    return dict(n=len(uids),videos=len(videos),contrasts=contrasts,
                cells={k:dict(mean=mean[j].tolist(),**contrasts[f'{k} minus {BASELINE}'])
                       for j,k in enumerate(cells)})


def analyze(out, smoke=False):
    metadata = read(out/'eval.json')
    cells = {p+'/'+s:read(out/'test'/f'{p}-{s}.json') for s in metadata['stages'] for p in ('retriever','E')}
    base = cells[BASELINE]
    fixture_uids = Data('test').uids[:8] if smoke else None
    control = gate(base,out,fixture_uids)
    # Step-4 labels enter here, after inference.
    with (SPLIT/'test.jsonl').open() as stream:
        labels = {q['uid']:q['s5_label'] for q in map(json.loads,stream)}
    if not smoke and base.keys()!=labels.keys():
        raise ValueError('Incomplete test coverage')
    assert all(d.keys()==base.keys() for d in cells.values())
    groups = {'all':list(base)}
    for name in ('clean','failed_supporting','failed_outside'):
        groups[name] = [u for u in base if labels[u]==name]
    assert sum(len(v) for k,v in groups.items() if k!='all')==len(base)
    groups.update({b:[u for u,r in base.items() if r['band']==b] for b in BANDS})
    results = {k:summarize(us,cells) for k,us in groups.items()}
    save(out/'analysis.json',results)
    noise = read(out/'noise.json')
    lines = ['Fixture results (fake solver)' if smoke else 'Frozen nb-s42 test results','',
             'Percentile 95% intervals use 5,000 paired video-cluster draws, seed 42.',
             'Accuracy and gold hit are percentages. Paired differences use fresh same-run cells.',
             control_summary(control),'',
             f"Training calibration: anchor jitter median {noise['anchor_jitter_median']:.6f}, "
             f"delta jitter median {noise['delta_jitter_median']:.6f}, threshold {noise['tau']:.6f}.",
             '','Frame checkpoint SHA-256 per cell (n/a for deterministic stages):']
    lines.extend(f'{k}: {v or "n/a"}' for k,v in metadata['frame_checkpoint_sha256'].items())
    lines.extend(['','Validation sweeps (selection by maximum mean dense reward):',
                  'questions   n   grammar accuracy   letter-argmax accuracy   mean dense reward'])
    for path in sorted((out/'steps').glob('*.json')):
        step = read(path)
        v = step.get('validation')
        if v:
            lines.append(f"{step['questions']:9} {v['n']:3} {v['grammar_accuracy']:18.4f} "
                         f"{v['letter_accuracy']:23.4f} {v['dense_reward']:19.4f}")
    for name,res in results.items():
        lines.extend(['',f"{name}   n={res['n']}   videos={res['videos']}",
                      'cell                   acc    logp    hit'])
        for k,stats in res['cells'].items():
            acc,logp,hit = stats['mean']
            lines.append(f'{k:19} {acc:6.2f} {logp:7.3f} {hit:6.2f}')
        lines.append('paired contrast                      Δacc [95% CI]                Δlogp [95% CI]               Δhit [95% CI]')
        for k,v in res['contrasts'].items():
            triples = [f'{d:+.3f} [{lo:+.3f},{hi:+.3f}]' for d,lo,hi in zip(v['delta'],v['lo'],v['hi'])]
            lines.append(f'{k:37} '+'  '.join(f'{t:27}' for t in triples))
    table = '\n'.join(lines)
    (out/'tables.txt').write_text(table)
    (out/'REPORT.md').write_text('## Solver test results\n\n```text\n'+table+'\n```\n')
    print(table,flush=True)
