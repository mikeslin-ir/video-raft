"""Dry plan by default. Workers inherit the queue and admitted card leases."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import importlib.util
import json
import math
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

if not __debug__:
    raise RuntimeError('Admission and artifact verification require Python assertions enabled')

import gates
import warmup_sweep
from binding import BASE, ENC, CONFIG, DATA, ENCODERS, HERE, SPLITS, baseline, baseline_jobs, digest, read, text_variant

spec = importlib.util.spec_from_file_location('baseline_dispatch',BASE/'launch.py')
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)
sys.path.remove(str(BASE.parent / "crossfit_b1_20261125"))
# Use an isolated instance of the baseline idle predicate with the four pinned UUIDs.
spec = importlib.util.spec_from_file_location('frame_card_status', dispatch.idle.__code__.co_filename)
card_status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(card_status)
CARDS = {0:'GPU-5a993571-e198-3959-4de1-0168c5e58192', 1:'GPU-0a31960b-6d63-e64d-17c0-48450b642da6',
         2:'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a', 3:'GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a'}
assert dispatch.CARDS == {i:CARDS[i] for i in (2,3)}
card_status.CARDS = CARDS


def allowed_cards(stage, requested, cfg=None):
    if cfg is not None and not cfg.get('rank_input', True):
        if requested not in ('0', '1', '0,1'):
            raise ValueError('Rank-free selector requires explicit --gpus 0, 1 or 0,1')
        if stage in ('features', 'all'):
            raise ValueError('Rank-free runs read existing feature caches. Use --stage chain.')
    if stage == 'val-reference':
        if requested not in (None, '2,3'):
            raise ValueError('val-reference permits GPUs 2 and 3 only (--gpus 2,3)')
        return (2,3)
    if stage == 'pilot':
        if requested != '0,1':
            raise ValueError('Pilot requires explicit --gpus 0,1')
        return (0, 1)
    if stage not in (*STAGES,'all','chain','warmup-sweep'):
        raise ValueError(f'Unknown stage {stage}')
    if requested in (None,'2','3','2,3','0','1','0,1'):
        return tuple(map(int,(requested or '2,3').split(',')))
    raise ValueError('Choose 0, 1, 0,1, 2, 3 or 2,3')


def card_paths(i):
    return (ENC/f'.gpu-{i}.lock',) if i in (0,1) else dispatch.card_paths(i)


STAGES = ('features','warmup','noise','grpo','eval','analyze')
QUEUE = HERE/'.queue.lock'
BASE_QUEUE = BASE/'.queue.lock'


def active_baseline():
    scripts = {BASE/n for n in ('launch.py','jobs.py','analysis.py','worker.py')}
    result = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = [os.fsdecode(a) for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
            if not args or not Path(args[0]).name.startswith('python'):
                continue
            cwd = (proc/'cwd').resolve()
            if any((cwd/a).resolve() in scripts for a in args[1:] if Path(a).name in {s.name for s in scripts}):
                result.append(proc.name)
            elif '-m' in args and any('baseline_newsplit_20261126' in a for a in args):
                result.append(proc.name)
        except (ProcessLookupError,FileNotFoundError,PermissionError):
            continue
    return result


def baseline_complete():
    path = BASE/'results.json'
    if not path.exists():
        raise RuntimeError('Baseline eval/analysis incomplete: results.json missing')
    from prepare_inputs import verified_ready
    verified_ready()
    gates.baseline_eval_ready()
    results = read(path)
    report_path = BASE/'REPORT.md'
    report = report_path.read_text()
    if '## Evaluation results' not in report:
        raise RuntimeError('Baseline analysis report incomplete')
    for model,split,view in baseline_jobs.cells():
        folder = baseline_jobs.folder(model,split,view)
        receipt_path = folder/'complete.json'
        if not receipt_path.is_file() or not receipt_path.stat().st_mtime_ns <= path.stat().st_mtime_ns <= report_path.stat().st_mtime_ns:
            raise RuntimeError(f'Baseline analysis has not been published after {model}/{split}/{view}')
        for s in ('all','clean','failed_supporting','failed_outside','failed_*'):
            summary = results[split+' / '+s]
            assert summary['questions']>=0
            if s=='all':
                assert summary['questions']==baseline.COUNTS[split]
            if summary['questions']:
                assert model+'/'+view in summary['accuracy'] and summary['paired']


def safe():
    found = active_baseline()
    if found:
        raise RuntimeError(f'Baseline launcher or worker alive ({", ".join(found)})')


def runtime(root=DATA):
    ipc = root/'ipc'
    ipc.mkdir(parents=True,exist_ok=True,mode=0o700)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONDONTWRITEBYTECODE='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',
               WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',TMPDIR='/proc/self/cwd/ipc',VLLM_RPC_BASE_PATH='/proc/self/cwd/ipc')
    for k in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','VLLM_CACHE_ROOT','VLLM_CONFIG_ROOT','HF_HOME','TORCH_HOME',
              'CUDA_CACHE_PATH','MPLCONFIGDIR','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','NUMBA_CACHE_DIR'):
        env[k] = str(root/'runtime'/k.lower())
    for k in ('WORLD_SIZE','LOCAL_WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT'):
        env.pop(k,None)
    return env


def tasks(stage, shards=1):
    return {'features':[f'{i}-of-{shards}' for i in range(shards)],'warmup':['fit'],'noise':['first','repeat'],'grpo':['fit'],
            'eval':['top8','gold']}[stage]


def validate_config(c):
    text_variant(c)
    if type(c.get('rank_input', True)) is not bool:
        raise ValueError('rank_input must be a boolean')
    if c.get('f1_pools', 'mixed') not in ('mixed', 'top8'):
        raise ValueError("f1_pools must be 'mixed' or 'top8'")
    if c.get('prior', 'residual') not in ('none', 'residual') or type(c.get('prior_learnable', True)) is not bool:
        raise ValueError('Invalid prior or prior_learnable')
    pools = c.get('warm_select', ['gold', 'top8-eligible'])
    if (not isinstance(pools, list) or not pools or any(k not in ('gold', 'top8', 'top8-eligible') for k in pools)
            or len(set(pools)) != len(pools)):
        raise ValueError('warm_select must list distinct validation pools')
    if c.get('budget_mode','per_clip') not in ('per_clip','shared') or type(c.get('num_workers',12)) is not int or c.get('num_workers',12) < 0:
        raise ValueError('Invalid budget_mode or num_workers')
    for k in ('width','heads','layers','warm_epochs','warm_batch','epochs','ppo_passes','noise_questions','kl_calibration_steps','val_every'):
        assert isinstance(c[k],int) and c[k]>0,k
    assert c['width']%c['heads']==0 and c['group_size']>=2 and isinstance(c['caption'],bool)
    assert 0<=c['alpha']<=1 and 0<c['epsilon']<1
    for k in ('lr','tau','warm_lr','adv_std_floor','clue_scale'):
        assert math.isfinite(c[k]) and c[k]>0,k
    for k in ('lambda_set','lambda_frame'):
        assert math.isfinite(c[k]) and c[k]>=0,k
    for k in ('delta_kl','delta_deadzone'):
        assert c[k]=='auto' or (math.isfinite(c[k]) and c[k]>=0),k


def queue_path(stage, encoder):
    # The externally managed feature loop retains its original queue and fd layout.
    return QUEUE if stage == 'features' else HERE/f'.{encoder}-selector.lock'


def protected(cards):
    return any(i in (2,3) for i in cards)


def guard_cards(stack, cards):
    if not protected(cards):
        return []
    safe()
    locks = [dispatch.lock(stack,BASE_QUEUE), *dispatch.guard(stack)]
    baseline_complete()
    return locks


def run_stage(stage,encoder,cfg_path,leader,guard,limit,requested=None,parts=None,variant_paths=None):
    cfg = read(cfg_path) if cfg_path is not None else {}
    cards = allowed_cards(stage,requested,cfg)
    rank_free = not cfg.get('rank_input', True)
    log_dir = HERE/'logs'/encoder
    if rank_free:
        from evaluate_frames import analysis_dir
        log_dir = analysis_dir(encoder, cfg)
    children = {}
    shards = min(limit,len(cards))
    pending = list(tasks(stage,shards) if parts is None else parts)
    paired = stage in ('grpo','pilot') and shards == 2
    groups = [cards] if paired else [(i,) for i in cards]
    first = {}
    error = None
    try:
        while pending or children:
            for group,(p,part) in list(children.items()):
                rc = p.poll()
                if rc is None:
                    continue
                if rank_free:
                    from pilot_launch import kill_workers
                    kill_workers(p)
                del children[group]
                if rc==75:
                    pending.insert(0,part)
                elif rc:
                    error = f'{stage}/{part} exited {rc}. See {log_dir}/'
            if error:
                pending.clear()
            for group in groups:
                if not pending or group in children or len(children)>=limit or (stage=='noise' and children):
                    continue
                i = group[0]
                if stage == 'features' and shards > 1:
                    part = f'{cards.index(i)}-of-{shards}'
                    if part not in pending:
                        continue
                else:
                    part = pending[0]
                if protected(group):
                    safe()
                if not all(card_status.idle(n) for n in group):
                    first.pop(group,None)
                    continue
                t = time.monotonic()
                if t-first.setdefault(group,t)<60:
                    continue
                first.pop(group)
                with ExitStack() as leases:
                    try:
                        files = [dispatch.lock(leases,p) for n in group for p in card_paths(n)]
                    except BlockingIOError:
                        continue
                    if not all(card_status.idle(n) for n in group):
                        continue
                    pending.remove(part)
                    exe = baseline.VLLM_PY if stage in ('noise','grpo','eval','pilot') else baseline.TRAIN_PY
                    fds = tuple(f.fileno() for f in [leader,*guard,*files])
                    worker_part = 'fit' if variant_paths else ('fit-pair' if paired else part)
                    worker_config = variant_paths[part] if variant_paths else cfg_path
                    cmd = [exe,'-Bu',str(HERE/'launch.py'),'_worker',str(i),stage,
                           worker_part,encoder,str(worker_config),requested or '2,3',*map(str,fds)]
                    logfile = log_dir/f'{stage}-{part}.log'
                    if stage == 'pilot':
                        logfile = HERE/'logs'/encoder/'pilot'/(cfg_path.parent.name + '.log')
                    logfile.parent.mkdir(exist_ok=True,parents=True)
                    cwd = cfg_path.parent if stage == 'pilot' else DATA
                    worker_env = runtime(cwd) if stage == 'pilot' else runtime()
                    env = dict(worker_env, **dispatch.device_env(i, CARDS[i]))
                    with logfile.open('ab') as stream:
                        proc = subprocess.Popen(cmd,cwd=cwd,env=env,pass_fds=fds,stdout=stream,stderr=subprocess.STDOUT,
                                                start_new_session=rank_free)
                    children[group] = proc,part
                    print('Admitted',stage,part,group,flush=True)
            if pending or children:
                time.sleep(1 if stage == 'pilot' and children else 60)
    finally:
        if rank_free:
            from pilot_launch import kill_workers
            for proc, _ in children.values():
                kill_workers(proc)
    if error:
        raise RuntimeError(error)


def verify_worker(i, stage, part, encoder, requested, fds, peer):
    cards = allowed_cards(stage,requested)
    assert stage in STAGES[:-1] and encoder in ENCODERS and i in cards
    paired = stage == 'grpo' and part == 'fit-pair'
    assert not peer or paired
    if paired:
        assert len(cards)==2 and i==cards[int(peer)]
    group = cards if paired else (i,)
    dispatch.bind_worker_device(i, CARDS[i])
    baseline_locks = (BASE_QUEUE,*dispatch.FOREIGN_LOCKS) if protected(cards) else ()
    expected = (queue_path(stage,encoder),*baseline_locks,*(p for n in group for p in card_paths(n)))
    for path,n in zip(expected,fds,strict=True):
        fd = int(n)
        assert os.path.samestat(os.fstat(fd),path.stat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if protected(cards):
        safe()
        baseline_complete()
    if stage == 'features':
        shard,shards = map(int,part.split('-of-'))
        assert shards in (1,len(cards)) and part in tasks(stage,shards)
        assert shards == 1 or cards[shard] == i
    else:
        assert paired or part in tasks(stage)
    return all(card_status.idle(n) for n in ((i,) if peer else group))


@contextmanager
def peer_connection(args):
    i,stage,part,encoder,config,requested,*fds = args
    second = allowed_cards(stage,requested)[1]
    client,server = Pipe()
    with client, server:
        cmd = [sys.executable,'-Bu',str(HERE/'launch.py'),'_peer',str(server.fileno()),
               str(second),stage,part,encoder,config,requested,*fds]
        env = dict(os.environ, **dispatch.device_env(second, CARDS[second]))
        with subprocess.Popen(cmd,env=env,pass_fds=(server.fileno(),*map(int,fds))) as proc:
            server.close()
            try:
                yield client if client.recv() == 'admitted' else None
            finally:
                client.close()
            if proc.wait() not in (0,75):
                raise RuntimeError('Second GRPO solver failed')


def worker(args, connection=None):
    i,stage,part,encoder,config,requested,*fds = args
    i = int(i)
    if stage == 'pilot':
        from pilot_launch import worker as pilot_worker
        return pilot_worker(sys.modules[__name__], args, connection)
    cfg = read(Path(config))
    validate_config(cfg)
    allowed_cards(stage, requested, cfg)
    ready = verify_worker(i,stage,part,encoder,requested,fds,connection is not None)
    if ready:
        gates.stage_gate(stage,encoder,cfg)
        group = allowed_cards(stage,requested) if part=='fit-pair' and connection is None else (i,)
        ready = all(card_status.idle(n) for n in group)
    if connection is not None:
        connection.send('admitted' if ready else 'busy')
    if not ready:
        return 75
    if stage=='features':
        from frame_features import extract
        from functools import lru_cache
        from frame_features import Frozen
        from binding import save
        @lru_cache(maxsize=1)
        def encoder_model(key):
            return Frozen(key,'cuda:0')
        started = time.monotonic()
        shard,shards = map(int,part.split('-of-'))
        records = [extract(encoder,split,cfg['caption'],encoder_model,shard=shard,shards=shards,
                           num_workers=cfg.get('num_workers',12)) for split in SPLITS]
        images = sum(r['images'] for r in records)
        seconds = sum(r['image_seconds'] for r in records)
        receipt = dict(gpu=i, uuid=CARDS[i], records=records, images=images, image_seconds=seconds,
                       images_per_second=images/seconds if seconds else None,
                       started=started, finished=time.monotonic())
        print(json.dumps(receipt),flush=True)
        save(HERE/'logs'/encoder/f'features-{part}.json',receipt)
    elif stage=='warmup':
        from training import warmup
        warmup(encoder,cfg)
    else:
        from fixed_solver import Solver, PairedSolver, serve
        from training import paths, noise, grpo
        from evaluate_frames import evaluate
        _,out = paths(encoder,cfg)
        cache = out/'rewards.sqlite'
        with ExitStack() as engines:
            def open_solver():
                solver = Solver(cache)
                if not cfg.get('rank_input', True):
                    engines.callback(solver.engine.llm_engine.engine_core.shutdown)
                    engines.callback(solver.db.close)
                return solver

            if connection is not None:
                serve(open_solver(),connection)
                return 0
            if part == 'fit-pair':
                with peer_connection(args) as peer:
                    if peer is None:
                        return 75
                    grpo(encoder,cfg,PairedSolver(open_solver(),peer))
                return 0
            solver = open_solver()
            print('Fixed solver',solver.sha,solver.runtime,flush=True)
            if stage=='noise':
                noise(encoder,cfg,solver,part)
            elif stage=='grpo':
                grpo(encoder,cfg,solver)
            else:
                evaluate(encoder,cfg,solver,part)
    return 0


def execute(stages,encoder,cfg,path,requested,limit,chain=False):
    cards = allowed_cards(stages[0],requested,cfg)
    for stage in stages:
        if stage == 'analyze':
            gates.wait_for(gates.baseline_eval_ready,'baseline evaluation')
            from evaluate_frames import analyze
            analyze(encoder,cfg)
            continue
        if chain and stage == 'warmup':
            gates.wait_for(lambda:gates.features_ready(encoder,cfg),f'{encoder} features on all splits')
        if chain and stage == 'noise':
            gates.wait_for(gates.solver_ready,'final nb-s42 adapter')
        with ExitStack() as stack:
            leader = dispatch.lock(stack,queue_path(stage,encoder),'a')
            guard = guard_cards(stack,cards)
            solver_sha = gates.stage_gate(stage,encoder,cfg)
            parts = tasks(stage,min(limit,len(cards)))
            if stage != 'features':
                parts = gates.unfinished(stage,parts,encoder,cfg,solver_sha)
            if not parts:
                print(stage,'already complete',flush=True)
            else:
                run_stage(stage,encoder,path,leader,guard,limit,requested,parts)
            if (stage == 'warmup' and not cfg.get('rank_input', True)
                    and encoder == 'siglip' and cfg.get('budget_mode', 'per_clip') == 'per_clip'):
                warmup_sweep.rank_comparison(encoder, cfg)
            if stage == 'features':
                from frame_features import Features
                for split in SPLITS:
                    features = Features(encoder,split,cfg['caption'],text_variant(cfg))
                    print(encoder, split, 'truncated:', features.truncated, flush=True)
                    features.db.close()
                stats = [read(HERE/'logs'/encoder/f'features-{part}.json') for part in parts]
                wall = max(r['finished'] for r in stats)-min(r['started'] for r in stats)
                images = sum(r['images'] for r in stats)
                print(f'Features committed {images:,} new images in {wall:.1f}s, '
                      f'{images/wall:.1f} images/s combined including startup and text.',flush=True)


def execute_sweep(encoder, configs, requested, limit):
    from binding import save
    cards = allowed_cards('warmup', requested)
    with ExitStack() as stack:
        leader = dispatch.lock(stack, queue_path('warmup', encoder), 'a')
        guard = guard_cards(stack, cards)
        pending = {}
        for name, cfg in configs.items():
            validate_config(cfg)
            path = warmup_sweep.config_path(name, cfg)
            save(path, cfg)
            gates.stage_gate('warmup', encoder, cfg)
            if gates.unfinished('warmup', ['fit'], encoder, cfg, None):
                pending[name] = path
        if pending:
            run_stage('warmup', encoder, None, leader, guard, limit, requested, list(pending), pending)
        for cfg in configs.values():
            if gates.unfinished('warmup', ['fit'], encoder, cfg, None):
                raise RuntimeError('Sweep worker exited without a completed F0 checkpoint')
        return warmup_sweep.report(encoder, configs, HERE/'logs'/encoder)


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--stage',choices=(*STAGES,'all','chain','warmup-sweep','pilot','val-reference'),required=True)
    p.add_argument('--encoder',choices=ENCODERS,default='clip-l14')
    p.add_argument('--max-gpus',type=int,choices=(1,2),default=2)
    p.add_argument('--gpus',help='Physical GPU list (default 2,3). Explicit 0, 1 or 0,1 enables those cards.')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--launch',action='store_true')
    a = p.parse_args()
    cfg = read(a.config)
    validate_config(cfg)
    if cfg.get('rank_input') is True:
        del cfg['rank_input']
    try:
        cards = allowed_cards(a.stage,a.gpus,cfg)
    except ValueError as exc:
        p.error(str(exc))
    stages = STAGES if a.stage=='all' else STAGES[1:] if a.stage=='chain' else (a.stage,)
    print('Stages',', '.join(stages),'encoder',a.encoder,'allowed cards',{i:CARDS[i] for i in cards},'limit',a.max_gpus)
    if a.stage == 'val-reference':
        from val_reference_launch import main as reference_main
        return reference_main(sys.modules[__name__], a, cfg)
    if a.stage == 'pilot':
        from pilot_launch import main as pilot_main
        pilot_main(sys.modules[__name__], a, cfg)
        return
    if a.stage == 'warmup-sweep':
        configs = warmup_sweep.variants(cfg)
        for name, variant in configs.items():
            print(name, warmup_sweep.config_path(name, variant))
        minutes = warmup_sweep.wall_minutes(30, min(len(cards), a.max_gpus))
        print(f'Estimated sweep training time {minutes:g} minutes at 35 s/epoch, plus admission and validation overhead.')
    else:
        from estimate import estimate
        budget = estimate(cfg)
        print(json.dumps(budget,indent=2),flush=True)
        if not cfg.get('rank_input', True):
            from training import checkpoint_dirs, noise_dir
            from evaluate_frames import analysis_dir, prediction_dir
            warm, f1 = checkpoint_dirs(a.encoder, cfg)
            print(f'F0 {warm}\nNoise {noise_dir(f1, cfg)}\nF1 {f1}\nReward cache {f1/"rewards.sqlite"}')
            print(f'Eval {prediction_dir(a.encoder, cfg)}\nAnalysis {analysis_dir(a.encoder, cfg)}')
            if a.stage == 'chain' and min(a.max_gpus, len(cards)) == 2:
                wall = budget['likely_two_gpu_wall_h']
                total = sum(wall[k] for k in ('warmup', 'noise', 'grpo', 'eval'))
                print(f'Estimated chain wall {total:.2f} h plus admission, startup and CPU analysis.')
    print(f"CUDA_VISIBLE_DEVICES='' {baseline.TRAIN_PY} -B outputs/{HERE.name}/launch.py --stage {a.stage} --encoder {a.encoder} --gpus {a.gpus or '2,3'} --max-gpus {a.max_gpus} --config {a.config.resolve()} --launch")
    if not a.launch:
        print('Plan only. No GPU polls or workers.')
        return
    if any(s!='analyze' for s in stages):
        receipt = read(HERE/'acceptance.json')
        from frame_data import manifest
        if not receipt['pass'] or any(digest(manifest(s)) != receipt['manifest_sha256'][s] for s in SPLITS):
            raise RuntimeError('Prepared frame manifests differ from CPU acceptance')
    if a.stage == 'warmup-sweep':
        execute_sweep(a.encoder, configs, a.gpus, a.max_gpus)
        return
    from binding import save, tag
    path = HERE/'configs'/(tag(cfg)+'.json')
    save(path,cfg)
    with ExitStack() as cleanup:
        if not cfg.get('rank_input', True):
            def terminate(sig, _frame):
                raise SystemExit(128 + sig)
            previous = signal.signal(signal.SIGTERM, terminate)
            cleanup.callback(signal.signal, signal.SIGTERM, previous)
        execute(stages,a.encoder,cfg,path,a.gpus,a.max_gpus,a.stage in ('all','chain'))


if __name__=='__main__':
    if sys.argv[1:2]==['_val_reference_worker']:
        from val_reference_launch import worker as reference_worker
        sys.exit(reference_worker(sys.modules[__name__], sys.argv[2:]))
    if sys.argv[1:2]==['_pilot_admit']:
        from pilot_launch import admit
        sys.exit(admit(sys.modules[__name__], Path(sys.argv[2])))
    if sys.argv[1:2]==['_worker']:
        sys.exit(worker(sys.argv[2:]))
    if sys.argv[1:2]==['_peer']:
        with Connection(int(sys.argv[2])) as conn:
            sys.exit(worker(sys.argv[3:],conn))
    main()
