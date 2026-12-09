"""CPU prerequisites and restart checks for selector stages."""
import sqlite3
import time

from binding import BASE, SPLITS, baseline, baseline_jobs, digest, read, text_variant


class Pending(RuntimeError):
    """An upstream publisher has not committed its output yet."""


def wait_for(check, description):
    while True:
        try:
            return check()
        except Pending as exc:
            print(f'Waiting for {description} ({exc}). Checking again in 5 min.', flush=True)
            time.sleep(300)


def features_ready(encoder, cfg):
    from frame_features import Features, dbpath
    for split in SPLITS:
        if not dbpath(encoder, split).is_file():
            raise Pending(f'{encoder}/{split} feature store missing')
        try:
            features = Features(encoder, split, cfg['caption'], text_variant(cfg))
        except (RuntimeError, sqlite3.OperationalError) as exc:
            raise Pending(f'{encoder}/{split} features incomplete: {exc}') from exc
        features.db.close()


def solver_ready():
    folder = BASE/'checkpoints/nb-s42'
    path = folder/'complete.json'
    if not path.is_file():
        raise Pending(f'{path} missing')
    rec = read(path)
    for key, artifact in [('recipe', BASE/'configs/nb-s42.json'),
                          ('views', baseline.INPUT/'views.json'),
                          ('adapter', folder/'adapter/adapter_model.safetensors')]:
        if rec[key] != digest(artifact):
            raise ValueError(f'nb-s42 {key} digest mismatch: {artifact}')
    return rec['adapter']


def baseline_eval_ready():
    cells = baseline_jobs.cells()
    for cell in cells:
        if not (baseline_jobs.folder(*cell)/'complete.json').is_file():
            raise Pending('missing baseline eval receipt for ' + '/'.join(cell))
    baseline_jobs.fit_receipts()
    for model, split, view in cells:
        folder = baseline_jobs.folder(model, split, view)
        cfg = baseline_jobs.config(model, split, view)
        if cfg['adapter']:
            cfg['adapter_sha256'] = digest(baseline.Path(cfg['adapter'])/'adapter_model.safetensors')
        rec = read(folder/'complete.json')
        assert rec == dict(rows=baseline.COUNTS[split], requests=2*baseline.COUNTS[split],
                           predictions=digest(baseline_jobs.prediction_path(model,split,view)),
                           config=digest(folder/'run_config.json'))
        assert read(folder/'run_config.json') == cfg and read(folder/'runtime.json')['vllm']=='0.11.2'


def checkpoint_sha(folder):
    path = folder/'complete.json'
    if not path.is_file():
        raise Pending(f'{path} missing')
    sha = read(path)['sha']
    if sha != digest(folder/'best.pt'):
        raise ValueError(f'Invalid checkpoint digest in {folder}')
    return sha


def stage_gate(stage, encoder, cfg):
    if stage == 'warmup':
        features_ready(encoder, cfg)
    elif stage in ('noise', 'grpo', 'eval'):
        sha = solver_ready()
        if stage == 'eval':
            from training import paths
            warm, out = paths(encoder, cfg)
            checkpoint_sha(out)
            identity = read(out/'identity.json')
            assert identity['solver'] == sha and identity['f0'] == checkpoint_sha(warm)
        return sha


def unfinished(stage, parts, encoder, cfg, solver_sha):
    from training import noise_dir, paths
    warm, out = paths(encoder, cfg)
    if stage in ('warmup', 'grpo'):
        folder = warm if stage == 'warmup' else out
        if (folder/'complete.json').is_file():
            checkpoint_sha(folder)
            if stage == 'grpo':
                identity = read(out/'identity.json')
                assert identity['solver'] == solver_sha and identity['f0'] == checkpoint_sha(warm)
            return []
    if stage == 'noise':
        out = noise_dir(out, cfg)
        parts = list(parts)
        for part, name in [('first','noise-first.json'), ('repeat','noise.json')]:
            if (out/name).is_file():
                if read(out/name)['adapter'] != solver_sha:
                    raise ValueError(f'Stale solver digest in {out/name}')
                parts.remove(part)
    if stage == 'eval':
        from evaluate_frames import eval_complete
        parts = [p for p in parts if not eval_complete(encoder,cfg,p,solver_sha)]
    return parts
