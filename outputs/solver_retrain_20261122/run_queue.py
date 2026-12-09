"""Print job plans by default. --launch runs the empty-GPU scheduler."""
import argparse
from dataclasses import asdict
import fcntl
import os
import subprocess
import time
from contextlib import contextmanager

from attempt import failure
from gpu_policy import QUEUE_ENV, Policy, eligible, memory_plan, snapshot
from pathlib import Path
from study import ADAPTERS, EXTRAS, HERE, STAGE_A, TEST, VALID, config, digest, now, read, reference_folder, save

RUNS = HERE / 'runs'
POLL = 60

# Full six-frame training is equivalent in the pre-F30 trainer, the interrupted
# F30 revision, and the revision that isolates F30 routing. Only these exact
# upgrades are allowed. Each new attempt records the actual current source hash.
TRAINER_RESUME_FROM = {
    '820d2c9076322a19faafe8d7a3cfa89c31e56e7dbab2d57bff99d7171f2a8852': (
        '6dd079fe34373a6c480295d4b672d90707efd921fcfb9b96fa0a6bfc38b5d0b0',
        '444ecb1ccb2f223aeaeb41deb01aec6775d6b6948b0f7a75b979b049f0907b94',
    ),
}


def plan(phase, names, extras=False):
    if phase == 'order':
        from clip_order import CONDITIONS, DATA, MODELS, variant
        return [(variant(model, condition), DATA) for condition in CONDITIONS for model in MODELS]
    if phase == 'stage-a-adapter':
        return [('scores-'+name, d) for d in STAGE_A for name in names]
    if phase == 'stage-a':
        return ([('scores', d) for d in STAGE_A] + [('reference','TR')]
                + ([('scores', d) for d in EXTRAS] if extras else []))
    if phase == 'reference':
        return [('reference', 'TR')]
    if phase == 'train':
        return [('train-'+name, 'TR') for name in names]
    if phase == 'eval-validation':
        return [('original','VG')] + [(name,d) for name in names for d in VALID]
    return [(name,d) for name in names for d in TEST] + [(name+'-NE',d) for name in names for d in ('D1','D2')]


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield handle


def directory(pair):
    return RUNS.joinpath(*pair)


def status(pair):
    p = directory(pair) / 'status.json'
    return read(p) if p.exists() else dict(state='queued', done=0, correct=0)


def report(jobs, poll, free, active=(), first=None, policy=Policy()):
    rows = []
    for v,d in jobs:
        rows.append(dict(variant=v, dataset=d, **status((v,d))))
    save(HERE/'queue_status.json', dict(updated=now(),jobs=rows,eligible_gpus=free,
         telemetry=poll,previous_poll=first,admission_policy=asdict(policy)))
    return rows


def recover(active, exits=None):
    # Children retain the job lock when the scheduler dies. Count all such jobs across phases.
    for path in RUNS.glob('*/*/status.json'):
        pair = tuple(path.parent.relative_to(RUNS).parts)
        with lock(path.parent / 'job.lock') as lease:
            s = read(path)
            if lease is None:
                active[pair] = s.get('gpu')
            elif s['state'] == 'running':
                code = (exits or {}).get(pair)
                s.update(failure(path.parent, s, 'Worker exited without final status', code))
                save(path, s)


def run_config(pair, path, admission):
    v,d = pair
    if v.startswith('order-'):
        from clip_order import DATA, order_config
        _, model, condition = v.split('-')
        c = order_config(model, condition)
        if d != DATA:
            raise ValueError(f'Expected {DATA} for order jobs')
        if path.exists():
            old = read(path)
            if any(old.get(k) != value for k, value in c.items() if k != 'gpu_memory_utilization'):
                raise ValueError(f'{path}: order config changed during resume')
            # The last batch can be durable before the completion checkpoint. In
            # that case the resumed worker never reloads the engine.
            if 'runtime' in old:
                c['runtime'] = old['runtime']
        return dict(c, gpu_memory_utilization=admission['gpu_memory_utilization'], admission=admission)
    adapter_scores = v.startswith('scores-')
    c = config('scores' if adapter_scores else v, d)
    files = ['worker.py','study.py','journal.py','gpu_policy.py','attempt.py','options.py']
    if adapter_scores:
        c['adapter'] = str(HERE/'checkpoints'/v.removeprefix('scores-')/'adapter')
    if c['variant'] in ('scores','reference'):
        files.append('scoring.py')
    if v.startswith('train-'):
        name = v.split('-')[1]
        files += ['train_evidence.py','configs/'+name+'.json']
        c['validation_sha256'] = config(v,'D3')['input_sha256']
        if name in ('B2','B3'):
            files += ['inputs/train_negatives.json','inputs/train_clips.jsonl']
            c['oracle_sha256'] = config(v,'TG')['input_sha256']
        if name == 'B3':
            files += [str((reference_folder()/'predictions.jsonl').relative_to(HERE))]
    else:
        c['adapter_sha256'] = digest(Path(c['adapter'])/'adapter_model.safetensors')
    c['code_sha256'] = {name:digest(HERE/name) for name in files}
    if path.exists():
        old = read(path)
        old_code = old.get('code_sha256', {})
        trainer_hash = c['code_sha256'].get('train_evidence.py')
        if ('smoke_steps' not in c and
                old_code.get('train_evidence.py') in TRAINER_RESUME_FROM.get(trainer_hash, ())):
            old_code['train_evidence.py'] = trainer_hash
        if any(old.get(k) != val for k, val in c.items() if k != 'gpu_memory_utilization'):
            raise ValueError(f'{path}: config changed during resume')
    return dict(c, gpu_memory_utilization=admission['gpu_memory_utilization'], admission=admission)


def start(pair, gpu, policy=Policy(), *, smoke_out=None):
    out = directory(pair) if smoke_out is None else smoke_out
    device_lock = HERE / '.runtime' / 'gpu-locks' / gpu
    with lock(device_lock) as device_lease, lock(out / 'job.lock') as lease:
        if lease is None or device_lease is None:
            return None
        device = snapshot()['devices'].get(gpu, {})
        if not policy.qualifies(gpu, device):
            return None
        path = out / 'status.json'
        s = read(path) if path.exists() else dict(done=0, correct=0)
        admission = memory_plan(device, s.get('retry_headroom_gib', policy.headroom_gib))
        if admission is None:
            return None
        admission.update(allow_shared=policy.allow_shared, min_free_gib=policy.min_free_gib)
        c = run_config(pair, out / 'run_config.json', admission)
        entry = 'order_worker.py' if pair[0].startswith('order-') else 'worker.py'
        if pair[0].startswith('scores-'):
            entry = 'adapter_score_worker.py'
            # The entry point only redirects D1 diagnostics. Keep its provenance
            # separate from the frozen inference configuration and scoring hashes.
            wrapper_hash = digest(HERE/entry)
            if s.get('adapter_worker_sha256', wrapper_hash) != wrapper_hash:
                raise ValueError(f'{out}: adapter worker changed during resume')
            s['adapter_worker_sha256'] = wrapper_hash
        save(out / 'run_config.json', c)
        stamp = now()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device['index']), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   SOLVER_INPUT_GPU_UUID=gpu,
                   PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   # vLLM changes its process title. Preserve /proc/PID/environ for ownership.
                   OPENBLAS_NUM_THREADS='1', SPT_NOENV='1', **{QUEUE_ENV: str(HERE)})
        with (out / 'worker.log').open('ab') as log:
            s.update(state='running', gpu=gpu, started=s.get('started') or stamp, attempt_started=stamp,
                     finished=None, attempts=s.get('attempts', 0)+1, admission=admission,
                     log_offset=log.tell(), smoke=smoke_out is not None or 'smoke_steps' in c)
            save(path, s)
            return subprocess.Popen([c['worker_python'], '-B', '-u', str(HERE/entry), str(out),
                                     str(lease.fileno())], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(lease.fileno(), device_lease.fileno()), env=env,
                                    start_new_session=True)


def launch(jobs, max_gpus, policy):
    previous = dict(devices={})
    children = {}
    last_error = None
    while True:
        exits = {pair: p.returncode for pair, p in children.items() if p.poll() is not None}
        for pair in exits:
            del children[pair]
        active = {}
        recover(active, exits)
        current = snapshot()
        if current.get('error') != last_error:
            last_error = current.get('error')
            print(now(), last_error or 'Driver telemetry restored', flush=True)
        free = [g for g in eligible(previous, current, policy) if g not in active.values()]
        rows = report(jobs, current, free, active, first=previous, policy=policy)
        ready = [(r['variant'], r['dataset']) for r in rows if r['state'] in ('queued', 'retry')
                 and (r['variant'], r['dataset']) not in active]
        headrooms = {(r['variant'], r['dataset']): r.get('retry_headroom_gib', policy.headroom_gib)
                     for r in rows}
        pending = ready.copy()
        for gpu in free:
            if len(active) >= max_gpus:
                break
            device = current['devices'][gpu]
            pair = next((p for p in pending if memory_plan(device, headrooms[p])), None)
            if pair is None:
                continue
            try:
                proc = start(pair, gpu, policy)
                if proc is None:
                    continue
                children[pair] = proc
                active[pair] = gpu
                print(now(), 'Starting', '/'.join(pair), 'on', gpu, flush=True)
            except Exception as exc:
                s = status(pair)
                failures = s.get('failures', []) + [dict(at=now(), error=repr(exc))]
                s.update(state='failed' if len(failures) >= 2 else 'retry', failures=failures, finished=now())
                save(directory(pair) / 'status.json', s)
            pending.remove(pair)
        report(jobs, current, [g for g in free if g not in active.values()], active, first=previous, policy=policy)
        if not ready and all(pair not in active for pair in jobs):
            return
        previous = dict(current, devices={g: s for g, s in current['devices'].items() if g not in active.values()})
        time.sleep(POLL)


def main():
    parser = argparse.ArgumentParser(description='Empty-GPU admission, two polls, maximum two workers')
    parser.add_argument('phase', choices=('stage-a','stage-a-adapter','reference','train','eval-validation','eval-test','order'))
    parser.add_argument('adapters', nargs='*')
    parser.add_argument('--extras', action='store_true', help='also score train gold/retrieved and D4-LV at shift zero')
    parser.add_argument('--smoke-steps', type=int)
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--max-gpus',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    if any(a not in ADAPTERS for a in args.adapters):
        parser.error('unknown adapter')
    names = list(dict.fromkeys(args.adapters))
    if args.phase == 'order' and names:
        parser.error('order uses original and B1')
    if args.phase == 'stage-a-adapter' and not names:
        parser.error('select at least one trained adapter to score')
    if args.phase == 'train' and not names:
        parser.error('select at least one training config')
    if args.phase in ('reference','stage-a') and names:
        parser.error('This phase uses the original adapter')
    if args.phase == 'eval-validation':
        names = names or list(ADAPTERS)
    if args.phase == 'eval-test':
        winner = read(HERE/'reports/B-selection.json')['adapter']
        names = names or [winner]
    if args.extras and args.phase != 'stage-a':
        parser.error('--extras requires stage-a')
    jobs = plan(args.phase,names,args.extras)
    if args.smoke_steps is not None:
        if (args.phase != 'train' or len(args.adapters) != 1 or names[0] not in ('B2','B3')
                or args.smoke_steps <= 0):
            parser.error('smoke requires a single training config (B2 or B3) and a positive microstep count')
        variant = f'train-{names[0]}-smoke-{args.smoke_steps}'
        jobs = [(variant + (f'-{time.time_ns()}' if args.launch else ''), 'TR')]
    if not args.launch:
        for pair in jobs:
            print(*pair)
        return
    if args.phase == 'train' and 'B3' in names:
        reference_folder()
    with lock(HERE/'.queue.lock') as leader:
        if leader is None:
            raise SystemExit('Another scheduler holds the study lock')
        launch(jobs,args.max_gpus,Policy())
        if any(status(p)['state']!='complete' for p in jobs):
            raise SystemExit('One or more jobs failed. Inspect runs/*/*/status.json.')


if __name__ == '__main__':
    main()
