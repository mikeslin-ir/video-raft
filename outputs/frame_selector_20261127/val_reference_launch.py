"""Private two-card admission and process lifecycle for the validation reference."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from binding import BASE, HERE, baseline, digest, read, save, tag
from frame_data import manifest
from gates import checkpoint_sha, solver_ready
from pilot_launch import kill_workers
from rank_diagnostic import CONFIG, ROOT, WARM
from val_reference import METHODS, REFERENCE, Dataset, score_shard, make_report

CARDS = (2, 3)
MARKER = BASE/'results.json'


def identity(cfg):
    if cfg != read(CONFIG) or tag(cfg) != '133bf1b293f108a9':
        raise ValueError('val-reference requires the F1 top-8 configuration')
    return dict(config=cfg, manifest=digest(manifest('val')), f0=checkpoint_sha(WARM), adapter=solver_ready(),
                step500=digest(REFERENCE), methods=METHODS, scoring=digest(HERE/'val_reference.py'))


def directory(inputs):
    return ROOT/('val-reference-'+tag(inputs))


def baseline_gate(api):
    if not MARKER.is_file():
        raise RuntimeError(f'Baseline evaluation/analysis incomplete. Missing {MARKER}')
    api.safe()
    api.baseline_complete()


def lease_paths(api, out):
    return (out/'run.lock', api.BASE_QUEUE, *api.dispatch.FOREIGN_LOCKS,
            *(path for i in CARDS for path in api.card_paths(i)))


def worker(api, args):
    i, root, *fds = args
    i, out = int(i), Path(root)
    if i not in CARDS:
        raise ValueError('val-reference permits GPUs 2 and 3 only')
    api.dispatch.bind_worker_device(i, api.CARDS[i])
    for fd, path in zip(map(int, fds), lease_paths(api, out), strict=True):
        if not os.path.samestat(os.fstat(fd), path.stat()):
            raise RuntimeError('Invalid val-reference lease')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs = read(out/'identity.json')
    if inputs != identity(inputs['config']) or out != directory(inputs):
        raise ValueError('Invalid val-reference inputs or output directory')
    baseline_gate(api)
    if not api.card_status.idle(i):
        return 75
    from fixed_solver import Solver
    solver = Solver(out/f'scores-{i}.sqlite')
    try:
        if solver.sha != inputs['adapter']:
            raise ValueError('Final solver adapter mismatch')
        data = Dataset('siglip','val',inputs['config'],'cuda:0')
        try:
            score_shard(inputs['config'], solver, data, data.uids(), CARDS.index(i), out)
        finally:
            data.features.db.close()
    finally:
        solver.db.close()
        solver.engine.llm_engine.engine_core.shutdown()
    return 0


def run_workers(api, out, leases):
    fds = tuple(f.fileno() for f in leases)
    children = []
    try:
        for i in CARDS:
            # Short per-worker Unix socket paths, separate sockets for independent engines.
            cwd = out/f'worker-{i}'
            cwd.mkdir(exist_ok=True)
            env = dict(api.runtime(cwd), **api.dispatch.device_env(i, api.CARDS[i]))
            cmd = [baseline.VLLM_PY, '-Bu', str(HERE/'launch.py'), '_val_reference_worker', str(i), str(out), *map(str,fds)]
            with (out/f'worker-{i}.log').open('ab') as log:
                children.append(subprocess.Popen(cmd, cwd=cwd, env=env, pass_fds=fds, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True))
        while True:
            codes = [p.poll() for p in children]
            for code in codes:
                if code not in (None,0,75):
                    raise RuntimeError(f'val-reference worker exited {code}. See {out}/worker-*.log')
            if 75 in codes:
                return False
            if codes == [0,0]:
                return True
            time.sleep(1)
    finally:
        for proc in children:
            kill_workers(proc)


def run(api, out):
    baseline_gate(api)
    with ExitStack() as stack:
        leader = api.dispatch.lock(stack, out/'run.lock', 'a')
        guards = api.guard_cards(stack, CARDS)
        first = None
        while True:
            idle = all(api.card_status.idle(i) for i in CARDS)
            if idle and first is not None and time.monotonic()-first >= 60:
                with ExitStack() as leases:
                    try:
                        cards = [api.dispatch.lock(leases, p) for i in CARDS for p in api.card_paths(i)]
                    except BlockingIOError:
                        cards = []
                    if cards and all(api.card_status.idle(i) for i in CARDS):
                        if run_workers(api, out, [leader,*guards,*cards]):
                            break
                first = None
            elif idle:
                if first is None:
                    first = time.monotonic()
            else:
                first = None
            print('Waiting for both GPUs 2 and 3 to pass idle admission.', flush=True)
            time.sleep(60)
        entries = read(manifest('val'))['entries']
        make_report(out, {u:e['q'] for u,e in entries.items()})


def main(api, args, cfg):
    if args.encoder != 'siglip' or args.max_gpus != 2:
        raise ValueError('val-reference requires SigLIP and two GPUs')
    inputs = identity(cfg)
    out = directory(inputs)
    pilot = read(ROOT/'pilot-f179b45a0f8adceb/pilot_report.json')
    cells = [pilot['pools'][k] for k in ('top8_with_clue','top8_without_clue')]
    rate = sum(c['solver_requests'] for c in cells)/sum(c['seconds_per_step']*c['groups'] for c in cells)
    requests = len(METHODS)*baseline.COUNTS['val']*2
    cmd = [baseline.TRAIN_PY,'-Bu',str(HERE/'launch.py'),'--stage','val-reference','--encoder','siglip',
           '--gpus','2,3','--config',str(args.config.resolve()),'--launch']
    print(f'Baseline completion marker {MARKER} (present={MARKER.is_file()})\nOutput {out}\n'
          f'{requests} requests / {rate:.3f} top-8 pilot requests/s = {requests/rate/60:.1f} minutes, '
          f'plus admission and engine startup.\nCUDA_VISIBLE_DEVICES="" {shlex.join(cmd)}', flush=True)
    if args.launch:
        baseline_gate(api)
        out.mkdir(exist_ok=True)
        save(out/'identity.json', inputs)
        def terminate(*_):
            raise SystemExit(128+signal.SIGTERM)
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            run(api, out)
        finally:
            signal.signal(signal.SIGTERM, previous)
