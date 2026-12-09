"""Epoch-1 gate, pilot-only artifact layout, and deadline supervision."""
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from binding import BASE, DATA, HERE, SPLITS, atomic_path, baseline, digest, read, save, tag

ADAPTER = BASE/'checkpoints/nb-s42/checkpoint-202'
B_CONFIG = HERE/'configs/warmup-B-96c8e29d327e2674.json'
DEFAULT_DEADLINE = '2026-11-27T08:15:00+08:00'
# Independent supervisor covers model startup, admission, blocked RPC and worker teardown.
REAP_RESERVE = 45


def cutoff(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError('Pilot deadline requires an explicit UTC offset')
    return stamp.timestamp()


def adapter_gate():
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from binding import baseline_jobs
    torch.set_num_threads(1)
    cfg = read(ADAPTER/'adapter_config.json')
    state = read(ADAPTER/'trainer_state.json')
    solver_cfg = baseline_jobs.config('nb-s42', 'val', 'top8')
    base = Path(cfg['base_model_name_or_path'])
    if (state['global_step'] != 202 or state['epoch'] != 1 or cfg['peft_type'] != 'LORA'
            or base.resolve() != Path(solver_cfg['model']).resolve()):
        raise ValueError(f'Unexpected epoch-1 adapter at {ADAPTER}')
    AutoTokenizer.from_pretrained(str(ADAPTER), local_files_only=True)
    dims = read(base/'config.json')['text_config']
    h, m = dims['hidden_size'], dims['intermediate_size']
    kv = dims['num_key_value_heads'] * dims['head_dim']
    rank = cfg['r']
    projections = {'q_proj': (h,h), 'k_proj': (h,kv), 'v_proj': (h,kv), 'o_proj': (h,h),
                   'gate_proj': (h,m), 'up_proj': (h,m), 'down_proj': (m,h)}
    if set(cfg['target_modules']) != projections.keys() or rank != 64:
        raise ValueError('Unexpected nb-s42 LoRA targets or rank')
    weights = ADAPTER/'adapter_model.safetensors'
    with safe_open(str(weights), framework='pt', device='cpu') as tensors:
        expected = {}
        for layer in range(dims['num_hidden_layers']):
            for proj, (inputs, outputs) in projections.items():
                block = 'mlp' if proj in ('up_proj','gate_proj','down_proj') else 'self_attn'
                name = f'base_model.model.model.language_model.layers.{layer}.{block}.{proj}'
                expected[name+'.lora_A.weight'] = (rank,inputs)
                expected[name+'.lora_B.weight'] = (outputs,rank)
        if set(tensors.keys()) != expected.keys():
            raise ValueError('Incomplete nb-s42 adapter')
        for name, shape in expected.items():
            tensor = tensors.get_tensor(name)
            if tensor.shape != shape or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f'Invalid adapter tensor {name}')
    return digest(weights)


def layout(identity):
    return DATA/'siglip'/('pilot-'+tag(identity))


def plan(cfg):
    from gates import checkpoint_sha
    from estimate import census_path
    from frame_data import schedule
    from pilot import balanced
    cfg = cfg.copy()
    deadline = cfg.pop('deadline', DEFAULT_DEADLINE)
    cutoff(deadline)
    if cfg != read(B_CONFIG) or tag(cfg) != '96c8e29d327e2674':
        raise ValueError('Pilot requires the frozen warmup-B configuration (plus optional deadline)')
    warm = DATA/'siglip/checkpoints'/read(HERE/'logs/siglip/warmup_sweep.json')['B']['checkpoint']
    identity = dict(config=cfg, deadline=deadline, adapter=str(ADAPTER), adapter_sha256=adapter_gate(),
                    adapter_config_sha256=digest(ADAPTER/'adapter_config.json'), f0_sha256=checkpoint_sha(warm),
                    questions=320, encoder='siglip', cuda_device_order='PCI_BUS_ID', cuda_visible_devices=['0','1'])
    lengths = read(census_path(cfg['budget_mode']))
    train = lengths['train']
    # Same likely token cost as estimate.py, including serial noise and paired GRPO.
    sec_per_token = .35*2.08/2500
    noise = sum(train[u][k][1] for u,k in schedule(train,cfg['seed'])[:32])*4*sec_per_token
    order = balanced(train, cfg['seed'], 320)
    train_s = sum(train[u][k][1] for u,k in order)*cfg['group_size']*sec_per_token/2 + .05*320
    val_s = sum(sum(pair['top8']) for pair in lengths['val'].values()) * sec_per_token * 7/2
    return identity, warm, dict(noise_seconds=noise, train_seconds=train_s, validation_seconds=val_s)


def kill_workers(proc):
    # The admission subprocess is a new session leader. Only this pilot and its
    # descendants inherit its group. Also reap engines if the leader exited first.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            time.sleep(3)
    proc.wait()


def supervise(proc, deadline, *, clock=time.time, sleep=time.sleep, cleanup=kill_workers):
    try:
        while proc.poll() is None:
            remaining = deadline - REAP_RESERVE - clock()
            if remaining <= 0:
                return 'deadline'
            sleep(min(1, remaining))
        return 'finished' if proc.returncode == 0 else 'failed'
    finally:
        cleanup(proc)


def main(launch, args, cfg):
    from pilot import report, STEP_RESERVE
    if args.encoder != 'siglip' or args.max_gpus != 2 or args.gpus != '0,1':
        raise ValueError('Pilot requires --encoder siglip --gpus 0,1 and two GPUs')
    identity, warm, estimate = plan(cfg)
    out = layout(identity)
    prod = DATA/'siglip/checkpoints'/('f1-'+tag(identity['config']))
    print(f'Read-only solver {ADAPTER}  SHA-256 {identity["adapter_sha256"]}\nRead-only F0-B {warm}')
    print(f'Production F1 {prod}\nProduction cache {prod/"rewards.sqlite"}\nPilot {out}\n'
          f'Pilot cache {out/"rewards.sqlite"}\nPilot logs {HERE/"logs/siglip/pilot"}')
    cmd = [baseline.TRAIN_PY, '-Bu', str(HERE/'launch.py'), '--stage','pilot','--encoder','siglip',
           '--gpus','0,1','--config',str(args.config.resolve()),'--launch']
    minutes = (estimate['noise_seconds'] + estimate['train_seconds'])/60
    print(f"Projected pilot wall {minutes:.1f} min for noise + 320 updates, plus admission and engine startup.\n"
          f"Deadline {identity['deadline']}\nCUDA_VISIBLE_DEVICES='' {shlex.join(cmd)}", flush=True)
    if not args.launch:
        print('Plan only. No GPU polls or workers.')
        return
    deadline = cutoff(identity['deadline'])
    out.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        launch.dispatch.lock(stack, out/'pilot.lock', 'a')
        if (out/'pilot_report.json').exists():
            print((out/'pilot_report.txt').read_text(), end='')
            if read(out/'pilot_report.json')['status'] == 'failed':
                raise RuntimeError('Previous pilot failed. See pilot log.')
            return
        if (out/'identity.json').exists() and read(out/'identity.json') != identity:
            raise ValueError('Pilot identity mismatch')
        save(out/'identity.json', identity)
        if (out/'schedule.json').exists() or (out/'noise-first.json').exists():
            status = 'interrupted'
        elif time.time() + STEP_RESERVE >= deadline:
            status = 'deadline'
        else:
            from frame_data import manifest
            receipt = read(HERE/'acceptance.json')
            if not receipt['pass'] or any(digest(manifest(s)) != receipt['manifest_sha256'][s] for s in SPLITS):
                raise RuntimeError('Prepared frame manifests differ from CPU acceptance')
            with atomic_path(out/'f0.pt') as tmp:
                shutil.copyfile(warm/'best.pt', tmp)
                if digest(tmp) != identity['f0_sha256']:
                    raise ValueError('F0-B changed during staging')
            log = HERE/'logs/siglip/pilot'/(out.name+'-admission.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('ab') as stream:
                proc = subprocess.Popen([sys.executable,'-Bu',str(HERE/'launch.py'),'_pilot_admit',
                                         str(out/'identity.json')], start_new_session=True,
                                        stdout=stream, stderr=subprocess.STDOUT)
                status = supervise(proc, deadline)
            if status == 'finished':
                status = read(out/'worker-status.json')['status']
        result = report(out, status, identity, estimate['validation_seconds'])
        print((out/'pilot_report.txt').read_text(), end='')
        if result['status'] == 'failed':
            raise RuntimeError(f'Pilot worker failed. See {HERE/"logs/siglip/pilot"}')


def admit(launch, path):
    from pilot import STEP_RESERVE
    ident = read(path)
    if path != layout(ident)/'identity.json':
        raise ValueError('Invalid pilot identity path')
    with ExitStack() as stack:
        while time.time()+STEP_RESERVE < cutoff(ident['deadline']):
            try:
                leader = launch.dispatch.lock(stack, launch.queue_path('grpo','siglip'), 'a')
                break
            except BlockingIOError:
                stack.close()
                time.sleep(1)
        else:
            save(path.parent/'worker-status.json', dict(status='deadline'))
            return
        guards = launch.guard_cards(stack, (0,1))
        launch.run_stage('pilot','siglip',path,leader,guards,2,'0,1',['fit'])


def worker(launch, args, connection):
    index, _, part, encoder, config, requested, *fds = args
    launch.allowed_cards('pilot', requested)
    assert encoder == 'siglip' and part == 'fit-pair'
    ready = launch.verify_worker(int(index), 'grpo', part, encoder, requested, fds, connection is not None)
    ident = read(Path(config))
    out = layout(ident)
    cfg = ident['config']
    if (Path(config) != out/'identity.json' or cfg != read(B_CONFIG) or ident['adapter'] != str(ADAPTER)
            or digest(ADAPTER/'adapter_config.json') != ident['adapter_config_sha256']):
        raise ValueError('Invalid pilot worker identity')
    group = (int(index),) if connection is not None else (0,1)
    ready = ready and all(launch.card_status.idle(i) for i in group)
    if connection is not None:
        connection.send('admitted' if ready else 'busy')
    if not ready:
        return 75
    from pilot import Pair, PilotSolver, STEP_RESERVE, serve, train
    from training import Dataset, load, prepare_model
    deadline = cutoff(ident['deadline'])
    def solver():
        engine = PilotSolver(out/'rewards.sqlite', adapter=ADAPTER)
        if engine.sha != ident['adapter_sha256']:
            raise ValueError('Epoch-1 solver digest mismatch')
        return engine
    if connection is not None:
        serve(solver(), connection)
        return 0
    status = 'deadline'
    if time.time()+STEP_RESERVE < deadline:
        with launch.peer_connection(args) as peer:
            if peer is None:
                return 75
            paired = Pair(solver(), peer)
            data = Dataset(encoder, 'train', cfg, 'cpu')
            model = prepare_model(encoder, cfg, 'cuda:0')
            model.load_state_dict(load(out/'f0.pt','cpu'))
            status = train(out, cfg, data, model, paired, deadline)
    save(out/'worker-status.json', dict(status=status))
    return 0
