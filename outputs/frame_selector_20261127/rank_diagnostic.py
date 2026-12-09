"""CPU rank interventions on full eight-clip validation pools."""
from collections import defaultdict
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch

from binding import HERE, atomic_path, digest, read, require_cpu, run_dir, save
from frame_data import pool
from frame_features import inputs
from gates import checkpoint_sha
from metrics import auc
from training import Dataset, groups_for, load, prepare_model

ROOT = run_dir('siglip')
CONFIG = HERE/'configs/f1-top8-133bf1b293f108a9.json'
WARM = ROOT/'checkpoints/f0-2bc42ee7c5c0fd2f'
F1 = 'f1-133bf1b293f108a9'
METHODS = ['SigLIP', *(f'{m}-{mode}' for m in ('F0', 'F1') for mode in ('true', 'clamp8', 'fixed4'))]
POOLS = ('top1-8', 'sample8', 'top9-16')
BANDS = ('1-8', '9-32')


def snapshot_latest():
    source = ROOT/'checkpoints'/F1/'latest.pt'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'snapshot.pt'
        for attempt in range(5):
            try:
                shutil.copyfile(source, path)
                state = load(path, 'cpu')
                return state['model'], dict(step=int(state['step']), sha256=digest(path), source=str(source))
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1)


def ranked_pool(store, uid, ranks):
    entry = store['entries'][uid]
    if list(ranks) == list(range(1, 9)):
        return pool(store, uid, 'top8')
    evidence = [dict(clip_id=entry['top32'][r-1], retrieval_rank=r) for r in ranks]
    row = dict(entry['top8'], evidence=evidence)
    return pool(dict(entries={uid: {'retrieved': row}}, clips=store['clips']), uid, 'retrieved')


def score_ranks(models, x):
    sim = x['images'] @ x['question']
    yield 'SigLIP', sim.numpy()
    orig = x['meta']
    for name, model in models.items():
        true = model(**x).numpy()
        yield name+'-true', true
        for mode in ('clamp8', 'fixed4'):
            meta = orig.clone()
            rank = meta[-1]
            if mode == 'clamp8':
                rank.clamp_(max=8)
            else:
                rank.fill_(4)
            scores = true if torch.equal(meta, orig) else model(**dict(x, meta=meta)).numpy()
            yield name+'-'+mode, scores


def measure(models, data, uid, ranks, cfg):
    p = ranked_pool(data.store, uid, ranks)
    labels = np.array(p.labels)
    eligible = [(BANDS[int(rank > 8)], g, k) for rank, (g, k) in zip(ranks, groups_for(p, cfg), strict=True)
                if labels[g].any()]
    per_clip = defaultdict(list)
    if eligible:
        encoder_picks = {}
        x = inputs(data.features, p, 'cpu')
        for method, scores in score_ranks(models, x):
            for band, g, k in eligible:
                y = labels[g]
                picks = np.argsort(-scores[g], kind='stable')[:k]
                if method == 'SigLIP':
                    encoder_picks[g.start] = set(picks)
                overlap = len(encoder_picks[g.start].intersection(picks)) / 6
                per_clip[band, method].append((y[picks].mean(), y[picks].any(), auc(y, scores[g]), overlap))
    return per_clip


def aggregate(questions):
    result = dict(questions=len(questions), clips=sum(map(len, questions)))
    for i, metric in enumerate(('precision', 'hit', 'auc', 'overlap')):
        values = [[c[i] for c in q if c[i] is not None] for q in questions]
        means = [np.mean(v) for v in values if v]
        result[metric] = float(np.mean(means)) if means else None
        if metric == 'auc':
            result.update(auc_questions=len(means), auc_clips=sum(map(len, values)))
    return result


def render(report):
    lines = [f"Val questions {report['val_questions']}, F1 snapshot step {report['F1']['step']}, seed 42",
             "L2 norm per rank row (group means)     0-8     9-32"]
    for name, norms in report['rank_norms'].items():
        lines.append(f"{name:<35} {norms['0-8']:7.3f}  {norms['9-32']:7.3f}")
    lines += ['AUC excludes all-positive clips. Overlap denominator is six.',
              'Pool      Band  Method         Q  Clips  AUC-Q AUC-Clips     P@6     H@6     AUC Overlap']
    for row in report['cells']:
        metrics = [f'{row[m]:7.4f}' if row[m] is not None else '      -' for m in ('precision','hit','auc','overlap')]
        lines.append(f"{row['pool']:<9} {row['band']:<5} {row['method']:<10} {row['questions']:5d} {row['clips']:6d}"
                     f" {row['auc_questions']:6d} {row['auc_clips']:9d} " + ' '.join(metrics))
    return '\n'.join(lines) + '\n'


@torch.inference_mode()
def main():
    require_cpu()
    torch.set_num_threads(1)
    cfg = read(CONFIG)
    models = {name: prepare_model('siglip', cfg, 'cpu').eval() for name in ('F0','F1')}
    f0_sha = checkpoint_sha(WARM)
    models['F0'].load_state_dict(load(WARM/'best.pt', 'cpu'))
    state, snapshot = snapshot_latest()
    models['F1'].load_state_dict(state)
    norms = {}
    for name, model in models.items():
        v = model.rank.weight.norm(dim=1).double()
        norms[name] = {'0-8': v[:9].mean().item(), '9-32': v[9:].mean().item(), 'rows': v.tolist()}
    data = Dataset('siglip', 'val', cfg, 'cpu')
    by_cell = defaultdict(list)
    rng = random.Random(42)
    for uid in sorted(data.uids()):
        n = len(data.store['entries'][uid]['top32'])
        sampled = sorted(rng.sample(range(1, n+1), 8))
        for name, ranks in zip(POOLS, (range(1,9), sampled, range(9,17)), strict=True):
            results = measure(models, data, uid, ranks, cfg)
            for (band, method), clips in results.items():
                by_cell[name, band, method].append(clips)
    data.features.db.close()
    cells = [dict(pool=p, band=b, method=m, **aggregate(by_cell[p,b,m]))
             for p in POOLS for b in BANDS for m in METHODS]
    report = dict(val_questions=len(data.uids()), seed=42, F1=snapshot, F0_sha256=f0_sha,
                  rank_norms=norms, cells=cells)
    save(ROOT/'rank_diagnostic/rank_diagnostic.json', report)
    table = render(report)
    with atomic_path(HERE/'logs/siglip/rank_diagnostic.txt') as tmp:
        tmp.write_text(table)
    print(table, end='')


if __name__ == '__main__':
    main()
