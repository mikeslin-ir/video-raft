"""Per-question ranking metrics, references, stratification and paired video bootstrap."""
from collections import defaultdict
import gzip
import json
import math

import numpy as np

from common import HERE, MODELS, POOLS, VARIANTS, atomic_path, lock, read, save
from features import load_features

KS = (6, 12, 48)
NAMES = [f'{metric}@{k}' for k in KS for metric in ('hit', 'precision')] + ['AUC']


def auc(y, scores):
    """Mann–Whitney probability with half credit for tied pairs."""
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    _, group, counts = np.unique(scores, return_inverse=True, return_counts=True)
    midranks = counts.cumsum() - (counts - 1) / 2
    return float((midranks[group[y == 1]].sum() - positives*(positives+1)/2) / (positives*negatives))


def ranked(y, scores):
    order = np.argsort(-scores, kind='stable')
    out = {}
    for k in KS:
        chosen = y[order[:k]]
        out[f'hit@{k}'] = float(chosen.any())
        out[f'precision@{k}'] = float(chosen.mean())
    return dict(out, AUC=auc(y, scores))


def references(y):
    n, pos = len(y), int(y.sum())
    uniform, random = {}, {}
    for k in KS:
        count = min(n, k)
        indices = np.rint(np.linspace(0, n-1, count)).astype(int)
        chosen = y[indices]
        uniform[f'hit@{k}'] = float(chosen.any())
        uniform[f'precision@{k}'] = float(chosen.mean())
        random[f'hit@{k}'] = 1 - math.comb(n-pos, count) / math.comb(n, count)
        random[f'precision@{k}'] = pos / n
    uniform['AUC'] = None  # A K-frame selection supplies no full score ordering.
    random['AUC'] = 0.5 if 0 < pos < n else None
    return {'uniform':uniform, 'random':random}


def scopes(q):
    return ['overall', 's5/' + q['s5_label'], 'interval/' + ('single' if q['single_interval'] else 'multi'),
            *('type/' + t for t in dict.fromkeys(q['question_type']))]


def cluster_ci(videos, diffs):
    """Resample videos within this cohort, retaining all paired questions per draw."""
    videos = np.asarray(videos)
    diffs = np.asarray(diffs, dtype=float)
    good = np.isfinite(diffs)
    if not good.any():
        return dict(n=0, videos=0, delta=None, ci95=None)
    clusters, ids, counts = np.unique(videos[good], return_inverse=True, return_counts=True)
    sums = np.bincount(ids, weights=diffs[good])
    rng = np.random.default_rng(42)
    values = []
    for _ in range(20):
        draw = rng.integers(len(clusters), size=(250, len(clusters)))
        values.extend(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    return dict(n=int(good.sum()), videos=len(clusters), delta=float(diffs[good].mean()),
                ci95=np.quantile(values, [.025, .975]).tolist())


def aggregate(groups):
    summary = []
    for (pool, scope), records in sorted(groups.items()):
        values, paired = {}, {}
        for method in records[0][1]:
            values[method] = {}
            for metric in NAMES:
                valid = [r[method][metric] for _,r in records if r[method][metric] is not None]
                values[method][metric] = dict(n=len(valid), mean=float(np.mean(valid)) if valid else None)
        for variant in VARIANTS:
            paired[variant] = {}
            for metric in NAMES:
                diffs = []
                for _, row in records:
                    a, b = (row[f'{name}/{variant}'][metric] for name in MODELS)
                    diffs.append(b-a if a is not None and b is not None else np.nan)
                paired[variant][metric] = cluster_ci([v for v,_ in records], diffs)
        summary.append(dict(pool=pool, scope=scope, questions=len(records), values=values,
                            siglip_minus_clip=paired))
    return summary


def result_markdown(result, root):
    lines = ['## Encoder results', '',
             'Means use equal question weights. Paired intervals resample videos 5,000 times (seed 42).',
             '', '| Pool | Method | Q | H@6 | P@6 | H@12 | P@12 | H@48 | P@48 | AUC (n) |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in result['groups']:
        if s['scope'] != 'overall':
            continue
        for method, metrics in s['values'].items():
            cells = [f'{metrics[m]["mean"]:.4f}' if metrics[m]['mean'] is not None else '—' for m in NAMES]
            cells[-1] += f' ({metrics["AUC"]["n"]})'
            lines.append('| ' + ' | '.join([s['pool'], method, str(s['questions']), *cells]) + ' |')
        if s['pool'] == 'P-top8':
            primary = s['siglip_minus_clip']['question']['hit@6']
    winner = 'SigLIP' if primary['delta'] > 0 else 'CLIP'
    lines += ['', '### Paired differences', '',
              'SigLIP minus CLIP, in percentage points with 95% video-cluster intervals. '
              'AUC is also scaled by 100 in this table.', '',
              '| Pool | Text | Metric | Q | Videos | Difference [95% CI] |',
              '|---|---|---|---:|---:|---:|']
    for group in result['groups']:
        if group['scope'] != 'overall':
            continue
        for variant, comparisons in group['siglip_minus_clip'].items():
            for metric, pair in comparisons.items():
                if pair['n']:
                    lo, hi = pair['ci95']
                    lines.append(f'| {group["pool"]} | {variant} | {metric} | {pair["n"]} | '
                                 f'{pair["videos"]} | {100*pair["delta"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |')
    lines += ['', f'On the prespecified P-top8 question-only hit@6 criterion, select **{winner}** '
              f'(SigLIP minus CLIP {primary["delta"]:+.4f}, 95% CI {primary["ci95"]}).',
              '', '| Encoder | Images | Images/s | Feature store bytes | Truncated Q | Truncated Q + options |',
              '|---|---:|---:|---:|---:|---:|']
    for name,c in result['costs'].items():
        lines.append(f'| {name} | {c["frames_encoded"]} | {c["images_per_second"]:.2f} | '
                     f'{c["feature_store_bytes"]} | {c["truncated"]["question"]} | {c["truncated"]["question_options"]} |')
    lines += ['', f'All breakdowns, denominators and paired intervals are in [{root.name} metrics]({root}/metrics.json).']
    return '\n'.join(lines) + '\n'


def evaluate(root, fake=False):
    with lock('fake-metrics' if fake else 'metrics'):
        return _evaluate(root, fake)


def _evaluate(root, fake):
    data = read(root / 'val.json')
    stores = {name:load_features(root, name, data) for name in MODELS}
    groups = defaultdict(list)
    with atomic_path(root / 'scores.jsonl.gz') as tmp, gzip.open(tmp, 'wt') as out:
        for q in data['questions']:
            for pool in POOLS:
                sample = q['pools'][pool]
                ids = sample['ids']
                y = np.asarray(sample['labels'], dtype=np.int8)
                eligible = pool == 'P-gold' or bool(y.any())
                row = references(y)
                scores = {}
                for name,(images,texts,_) in stores.items():
                    # Renormalize stored float16 values in float32 for cosine scores.
                    x = images[ids].astype(np.float32)
                    x /= np.linalg.norm(x, axis=1, keepdims=True)
                    for variant in VARIANTS:
                        t = texts[q['uid'], variant].astype(np.float32)
                        sims = x @ (t / np.linalg.norm(t))
                        method = f'{name}/{variant}'
                        scores[method] = sims.tolist()
                        row[method] = ranked(y, sims)
                item = dict(uid=q['uid'], video_id=q['video_id'], pool=pool, eligible=eligible,
                            frame_ids=ids, labels=sample['labels'], scores=scores)
                out.write(json.dumps(item, separators=(',', ':')) + '\n')
                if eligible:
                    for scope in scopes(q):
                        groups[pool, scope].append((q['video_id'], row))
    result = dict(groups=aggregate(groups), costs={k:v[2] for k,v in stores.items()})
    save(root / 'metrics.json', result)
    if not fake:
        report = HERE / 'REPORT.md'
        base = report.read_text().split('\n## Encoder results\n')[0].rstrip()
        base = base.replace('The production feature stores and encoder comparison are pending the GPU run.',
                            'The production feature stores and encoder comparison are complete.')
        with atomic_path(report) as tmp:
            tmp.write_text(base + '\n\n' + result_markdown(result, root))
    return result
