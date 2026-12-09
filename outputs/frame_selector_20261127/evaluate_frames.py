"""Deterministic test cells, frozen baseline comparisons and paired cluster intervals."""
from itertools import combinations

import numpy as np

from binding import HERE, baseline, baseline_jobs, digest, indexed, read, run_dir, save
from frame_data import manifest, pool
from metrics import cluster_ci
from pools import label
from training import Dataset, checkpoint_dirs, paths, prepare_model, load, score_view

METHODS = ('fs','simtopk','f0')
REFERENCES = ('top8','gold-V0','gold-clue48')


def prediction_dir(encoder,cfg):
    return run_dir(encoder)/'predictions'/checkpoint_dirs(encoder,cfg)[1].name/'test'


def analysis_dir(encoder,cfg):
    return HERE/'logs'/encoder/checkpoint_dirs(encoder,cfg)[1].name


def ranked_predictions(encoder, kind, manifest_sha, adapter_sha):
    """Read the archived test arm after verifying its model, solver, split and prediction bytes."""
    from gates import checkpoint_sha
    ranked = read(HERE/'configs/f1-top8-133bf1b293f108a9.json')
    _, f1 = checkpoint_dirs(encoder, ranked)
    dest = prediction_dir(encoder, ranked)
    receipt = read(dest/(kind+'-complete.json'))
    if receipt['f1'] != checkpoint_sha(f1) or receipt['adapter'] != adapter_sha:
        raise ValueError(f'Ranked {kind} checkpoint or solver mismatch')
    path = dest/f'fs-{kind}.json'
    analysis = read(analysis_dir(encoder, ranked)/'analysis-complete.json')['inputs']
    sha = digest(path)
    if (sha != receipt['predictions']['fs'] or sha != analysis['selector'][f'fs-{kind}']
            or analysis['manifest'] != manifest_sha):
        raise ValueError(f'Ranked {kind} predictions or test manifest mismatch')
    return path, dict(f1=receipt['f1'], adapter=adapter_sha, predictions=sha)


def reference(view, store):
    c = baseline_jobs.config('nb-s42','test',view)
    folder = baseline_jobs.folder('nb-s42','test',view)
    path = baseline_jobs.prediction_path('nb-s42','test',view)
    receipt = read(folder/'complete.json')
    assert receipt['predictions']==digest(path) and receipt['rows']==len(store['entries'])
    assert read(folder/'run_config.json')['adapter_sha256']==digest(baseline.Path(c['adapter'])/'adapter_model.safetensors')
    records = indexed(path)
    rows = indexed(baseline.Path(c['data']))
    assert records.keys()==rows.keys()==store['entries'].keys()
    for u,r in rows.items():
        rec = records[u]
        baseline_jobs.validate(rec,r,view)
        frames = [p for e in r['evidence'] for p in e['frame_paths']]
        rec.update(selected_paths=frames,inclue_precision=sum(label(p,r['clue_intervals']) for p in frames)/len(frames))
    return records


def eval_receipt(encoder, cfg, kind, solver_sha):
    warm, f1 = paths(encoder,cfg)
    dest = prediction_dir(encoder,cfg)
    return dict(f0=read(warm/'complete.json')['sha'], f1=read(f1/'complete.json')['sha'],
                adapter=solver_sha, predictions={m:digest(dest/(m+'-'+kind+'.json')) for m in METHODS})


def eval_complete(encoder, cfg, kind, solver_sha):
    path = prediction_dir(encoder,cfg)/(kind+'-complete.json')
    if not path.exists():
        return False
    if read(path) != eval_receipt(encoder,cfg,kind,solver_sha):
        raise ValueError(f'Test predictions differ from receipt {path}')
    return True


def evaluate(encoder,cfg,solver,kind,device='cuda:0'):
    warm,f1 = paths(encoder,cfg)
    model = prepare_model(encoder,cfg,device)
    data = Dataset(encoder,'test',cfg,device)
    dest = prediction_dir(encoder,cfg)
    for method in METHODS:
        view = method+'-'+kind
        if method!='simtopk':
            ck = f1 if method=='fs' else warm
            assert digest(ck/'best.pt')==read(ck/'complete.json')['sha']
            model.load_state_dict(load(ck/'best.pt',device))
        result = []
        score_view(data,model,solver,kind,method,view,data.uids(),result.append,cfg)
        save(dest/(view+'.json'),result)
    save(dest/(kind+'-complete.json'),eval_receipt(encoder,cfg,kind,solver.sha))


def compare(questions,arms):
    results = {}
    subsets = ['all',*sorted({q['s5_label'] for q in questions}),'failed_*']
    for s in subsets:
        group = [q for q in questions if s=='all' or q['s5_label']==s or (s=='failed_*' and q['s5_label'].startswith('failed_'))]
        if not group:
            continue
        stats,paired = {},{}
        videos = [q['video_id'] for q in group]
        for name,records in arms.items():
            rs = [records[q['uid']] for q in group]
            stats[name] = dict(accuracy=float(np.mean([r['correct'] for r in rs])),
                               mean_logp=float(np.mean([r['logp_gold'] for r in rs])),
                               inclue_precision=float(np.mean([r['inclue_precision'] for r in rs])))
        for a,b in combinations(arms,2):
            diff = [100*(int(arms[a][q['uid']]['correct'])-int(arms[b][q['uid']]['correct'])) for q in group]
            paired[a+' minus '+b] = cluster_ci(videos,diff)
        results[s] = dict(questions=len(group),videos=len(set(videos)),cells=stats,paired_accuracy_pp=paired)
    return results


def analyze(encoder,cfg):
    dest = prediction_dir(encoder,cfg)
    test_manifest = manifest('test')
    views = [m+'-'+k for k in ('top8','gold') for m in METHODS]
    folder = analysis_dir(encoder,cfg)
    receipt = folder/'analysis-complete.json'
    sources = dict(manifest=digest(test_manifest),
                   selector={v:digest(dest/(v+'.json')) for v in views},
                   baseline={v:digest(baseline_jobs.folder('nb-s42','test',v)/'complete.json') for v in REFERENCES})
    ranked_paths = {}
    if encoder == 'siglip' and not cfg.get('rank_input', True) and cfg.get('budget_mode', 'per_clip') == 'per_clip':
        sources['fs-rank'] = {}
        for kind in ('top8', 'gold'):
            adapter = read(dest/(kind+'-complete.json'))['adapter']
            path, identity = ranked_predictions(encoder, kind, sources['manifest'], adapter)
            ranked_paths['fs-rank-'+kind] = path
            sources['fs-rank'][kind] = identity
    outputs = (dest/'even-top8.json', folder/'analysis.json', folder/'REPORT.md')
    if receipt.is_file() and all(p.is_file() for p in outputs):
        if read(receipt) == dict(inputs=sources, outputs={p.name:digest(p) for p in outputs}):
            print('Analysis already complete',flush=True)
            return
    store = read(test_manifest)
    assert len(store['entries']) == baseline.COUNTS['test']
    references = {view:reference(view,store) for view in REFERENCES}
    save(dest/'even-top8.json',[dict(r,view='even-top8') for r in references['top8'].values()])
    arms = {}
    for view in [*views, *ranked_paths, 'even-top8']:
        recs = read(ranked_paths.get(view, dest/(view+'.json')))
        source_view = view.replace('fs-rank-', 'fs-') if view in ranked_paths else view
        arm = {r['uid']:r for r in recs}
        assert len(recs)==len(arm)==len(store['entries']) and arm.keys()==store['entries'].keys()
        for u,r in arm.items():
            p = pool(store,u,view.split('-')[-1])
            idx = {v:i for i,v in enumerate(p.paths)}
            ids = [idx[v] for v in r['selected_paths']]
            assert ids == sorted(set(ids))
            if view == 'even-top8':
                assert ids == p.v0()
            elif cfg.get('budget_mode', 'per_clip') == 'per_clip':
                assert [len(e['frame_paths']) for e in p.choice(ids)['evidence']] == [min(6,n) for n in p.clip_sizes()]
            else:
                assert len(ids) == min(48,len(p.paths))
            baseline_jobs.validate(r,p.choice(ids,source_view),source_view)
            assert r['inclue_precision']==sum(p.labels[i] for i in ids)/len(ids)
        arms[view] = arm
    for view, records in references.items():
        arms['baseline-'+view] = records
    results = compare([e['q'] for e in store['entries'].values()],arms)
    ident = checkpoint_dirs(encoder,cfg)[1].name
    save(folder/'analysis.json',results)
    lines = ['# Test results', '', f'{encoder}, {ident}. Intervals resample videos 5,000 times with seed 42.','']
    for k,res in results.items():
        lines.extend([f"## {k} · {res['questions']} questions · {res['videos']} videos",'',
                      '| View | Accuracy (%) | Mean gold log probability | In-clue precision |','|---|---:|---:|---:|'])
        for v,stat in res['cells'].items():
            lines.append(f"| {v} | {100*stat['accuracy']:.2f} | {stat['mean_logp']:.4f} | {stat['inclue_precision']:.4f} |")
        lines.extend(['','| Paired difference | Δ (pp) | 95% CI (pp) |','|---|---:|---:|'])
        for v,item in res['paired_accuracy_pp'].items():
            lo,hi = item['ci95']
            lines.append(f"| {v} | {item['delta']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines.append('')
    baseline.atomic(folder/'REPORT.md','\n'.join(lines))
    save(receipt,dict(inputs=sources,outputs={p.name:digest(p) for p in outputs}))


if __name__=='__main__':
    import sys
    from pathlib import Path
    from binding import ENCODERS, require_cpu
    require_cpu()
    encoder,config = sys.argv[1:]
    if encoder not in ENCODERS:
        raise ValueError(encoder)
    from gates import wait_for, baseline_eval_ready
    wait_for(baseline_eval_ready, 'baseline evaluation')
    analyze(encoder,read(Path(config)))
