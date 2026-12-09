"""Four F0 configurations and the validation comparison of their best checkpoints."""
import math

from binding import HERE, atomic_path, read, save, tag

OBSERVED_EPOCH_SECONDS = 35

VARIANTS = {
    'A': dict(prior='residual', warm_lr=3e-4, alpha=.5),
    'B': dict(prior='residual', warm_lr=1e-4, alpha=.5),
    'C': dict(prior='none', warm_lr=3e-4, alpha=.5),
    'D': dict(prior='residual', warm_lr=3e-4, alpha=.8),
}


def variants(base, epochs=30):
    return {name: dict(base, warm_epochs=epochs, **overrides) for name, overrides in VARIANTS.items()}


def config_path(name, cfg):
    return HERE/'configs'/f'warmup-{name}-{tag(cfg)}.json'


def wall_minutes(epochs, cards):
    return math.ceil(len(VARIANTS)/cards) * epochs * OBSERVED_EPOCH_SECONDS / 60


def report(encoder, configs, dest):
    from training import paths, precision_suffix
    rows = {}
    lines = []
    for variant, cfg in configs.items():
        warm, _ = paths(encoder, cfg)
        best = read(warm/'best.json')
        rows[variant] = dict(config=cfg, config_file=config_path(variant, cfg).name, checkpoint=warm.name, **best)
        lines.append(f"{variant}  epoch {best['epoch']:2}  selector {best['selector_score']:.4f}  "
                     f"encoder {best['encoder_score']:.4f}  delta {best['delta']:+.4f}")
        metrics = ['hit@'+precision_suffix(cfg), 'precision@'+precision_suffix(cfg), 'auc/pool', 'auc/clip']
        lines.append(f"{'pool/method':24}" + ''.join(f'{m:>23}' for m in metrics))
        for cell, values in best['metrics'].items():
            columns = []
            for m in metrics:
                value = values[m]
                mean = 'NA' if value['mean'] is None else f"{value['mean']:.4f}"
                columns.append(f"{mean} ({value['n']})")
            lines.append(f'{cell:24}' + ''.join(f'{column:>23}' for column in columns))
        lines.append('')
    table = '\n'.join(lines) + '\n'
    save(dest/'warmup_sweep.json', rows)
    with atomic_path(dest/'warmup_sweep.txt') as tmp:
        tmp.write_text(table)
    print(table, flush=True)
    return rows


def rank_comparison(encoder, cfg):
    """Compare the best rank-free checkpoint to the published B sweep row on the same metrics."""
    from training import checkpoint_dirs
    warm, _ = checkpoint_dirs(encoder, cfg)
    best = read(warm/'best.json')
    ranked = read(HERE/'logs'/encoder/'warmup_sweep.json')['B']
    print(f"F0 validation · B with rank (epoch {ranked['epoch']}) and rank-free (epoch {best['epoch']})")
    print(f"{'Pool':16} {'Metric':18} {'B with rank (n)':>19} {'Rank-free (n)':>19}")
    for kind in ('gold', 'top8-eligible'):
        for metric in ('precision@6/clip', 'auc/clip'):
            values = []
            for row in (ranked, best):
                cell = row['metrics'][kind+'/selector'][metric]
                mean = cell['mean']
                value = 'NA' if mean is None else f'{mean:.4f}'
                values.append(f"{value} ({cell['n']})")
            print(f'{kind:16} {metric:18} {values[0]:>19} {values[1]:>19}', flush=True)
