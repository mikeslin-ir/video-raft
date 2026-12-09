"""Stage B queue for the two holder-managed cards. Plans are CPU-only by default."""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import worker
from attempt import failure
from f30_inputs import F30_NAMES, build, eval_config
from gpu_policy import Policy, QUEUE_ENV, eligible, memory_plan, snapshot
from run_queue import POLL, directory, lock, status
from study import ADAPTERS, HERE, TEST, TRAIN_PY, VALID, config, digest, now, read, reference_folder, save

HOLD = HERE.parent/'gpu_hold'
CARDS = {'2':'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a',
         '3':'GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a'}
POLICY = Policy(gpus=tuple(CARDS.values()))


def holder(pid):
    proc = Path('/proc')/str(int(pid))
    try:
        return proc.stat().st_uid == os.getuid() and b'GPU_HOLD=1' in (proc/'environ').read_bytes().split(b'\0')
    except OSError:
        return False


def release_candidates(devices, busy, slots, root=HOLD):
    """Request up to slots releases. A pending holder registration blocks idle polling."""
    ready = {}
    for idx,uuid in CARDS.items():
        d = devices.get(uuid, {})
        if (slots <= 0 or uuid in busy or d.get('index') != int(idx) or
                not d.get('whole_gpu') or not d.get('process_list_known')):
            continue
        pids = d['pids']
        if pids and not all(holder(p) for p in pids):
            continue
        if not pids and not POLICY.qualifies(uuid,d):
            continue
        release = root/'release'/idx
        release.touch(exist_ok=True)
        slots -= 1
        if not pids and not (root/'run'/f'{uuid}.json').exists():
            ready[uuid] = d
    return dict(devices=ready)


def plan(phase, names, smoke_steps=None):
    if phase == 'baselines':
        return [('original-F30',d) for d in ('VG','D4-CG','D4-LV')]
    if phase == 'train':
        suffix = f'-smoke-{smoke_steps}' if smoke_steps else ''
        return [('train-'+n+suffix,'TR') for n in names]
    if phase == 'eval-validation':
        return ([('original','VG')] if any(n in ADAPTERS for n in names) else []) + [(n,d) for n in names for d in VALID]
    return [(n,d) for n in names for d in TEST] + [(n+'-NE',d) for n in names for d in ('D1','D2')]


def job_config(pair):
    variant,dataset = pair
    files = ['stage_b_queue.py','f30_inputs.py','frame_inputs.py','frame_density/study.json',
             'worker.py','study.py','gpu_policy.py','journal.py','attempt.py']
    if variant.startswith('train-'):
        name,smoke,rest = variant.removeprefix('train-').partition('-smoke-')
        c = dict(config('train-'+name,dataset), recipe=name, worker_python=TRAIN_PY)
        if smoke:
            c['smoke_steps'] = int(rest.split('-')[0])
        files += ['configs/'+name+'.json','train_evidence.py','options.py','inputs/catalog.json']
        if name in F30_NAMES:
            files += ['f30_census.py',f'verification/census-{name}.json']
        if read(HERE/'configs'/f'{name}.json')['mixture']:
            files += ['inputs/train_negatives.json','inputs/train_clips.jsonl',
                      str(reference_folder()/'predictions.jsonl')]
    else:
        c = eval_config(variant,dataset)
        c['adapter_sha256'] = digest(Path(c['adapter'])/'adapter_model.safetensors')
    return dict(c,code_sha256={f:digest(HERE/f) for f in files})


def spawn(pair, uuid):
    out = directory(pair)
    with lock(HERE/'.runtime/gpu-locks'/uuid) as gpu, lock(out/'job.lock') as job:
        if gpu is None or job is None:
            return
        c = job_config(pair)
        path = out/'run_config.json'
        if path.exists():
            old = read(path)
            if any(old.get(k) != v for k,v in c.items() if k != 'gpu_memory_utilization'):
                raise ValueError(f'{path}: immutable inputs changed')
        d = snapshot()['devices'].get(uuid,{})
        if not POLICY.qualifies(uuid,d) or CARDS.get(str(d.get('index'))) != uuid:
            return
        admission = memory_plan(d,POLICY.headroom_gib)
        if admission is None:
            return
        admission.update(allow_shared=False,min_free_gib=POLICY.min_free_gib)
        save(path,dict(c,admission=admission,gpu_memory_utilization=admission['gpu_memory_utilization']))
        s = status(pair)
        stamp = now()
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(d['index']),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   SOLVER_INPUT_GPU_UUID=uuid,PYTHONDONTWRITEBYTECODE='1',SPT_NOENV='1',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',**{QUEUE_ENV:str(HERE)})
        with (out/'worker.log').open('ab') as log:
            s.update(state='running',gpu=uuid,started=s.get('started',stamp),attempt_started=stamp,
                     attempts=s.get('attempts',0)+1,admission=admission,log_offset=log.tell(),
                     smoke='smoke_steps' in c)
            save(out/'status.json',s)
            return subprocess.Popen([c['worker_python'],'-B','-u',__file__,'worker',str(out),str(job.fileno())],
                                    cwd=HERE,env=env,pass_fds=(gpu.fileno(),job.fileno()),stdout=log,stderr=subprocess.STDOUT,
                                    start_new_session=True)


def execute(out, fd):
    s = read(out/'status.json')
    c = read(out/'run_config.json')
    uuid = s['gpu']
    index = os.environ.get('CUDA_VISIBLE_DEVICES')
    if (CARDS.get(index) != uuid or os.environ.get('SOLVER_INPUT_GPU_UUID') != uuid
            or os.fstat(fd).st_ino != (out/'job.lock').stat().st_ino):
        raise RuntimeError('worker lacks the assigned Stage B device or job lease')
    if 'recipe' not in c:
        worker.build = build  # Same worker hook as the archived frame-density study.
        worker.execute(out,fd)
        return
    from train_evidence import run_training
    started = time.monotonic()
    try:
        d = snapshot()['devices'].get(uuid,{})
        if d.get('index') != int(index) or not POLICY.qualifies(uuid,d):
            s.update(state='queued',last_event='occupancy changed before model load')
        else:
            split = c['recipe'].startswith('B3') and any(f.get('kind')=='oom' for f in s.get('failures',[]))
            run_training(c['recipe'], split_backward=split,smoke_steps=c.get('smoke_steps'))
            s.update(state='complete',done=c.get('smoke_steps',c['rows']),finished=now(),split_backward=split)
    except KeyboardInterrupt:
        s.update(state='queued',last_event='worker interrupted')
    except Exception:
        import traceback
        s.update(failure(out,s,traceback.format_exc()))
        raise
    finally:
        s.update(wall_seconds=s.get('wall_seconds',0)+time.monotonic()-started,updated=now())
        save(out/'status.json',s)


def launch(jobs, limit):
    previous = dict(devices={})
    children = {}
    while True:
        busy, pending = set(), []
        for pair in jobs:
            s = status(pair)
            if s['state']=='running':
                with lock(directory(pair)/'job.lock') as lease:
                    if lease is None:
                        busy.add(s['gpu'])
                        continue
                    s.update(failure(directory(pair),s,'worker exited before final status'))
                    save(directory(pair)/'status.json',s)
            if pair in children and children[pair].poll() is not None:
                del children[pair]
            if s['state'] in ('queued','retry'):
                pending.append(pair)
        if not pending and not busy:
            return
        current = release_candidates(snapshot()['devices'],busy,min(len(pending),limit-len(busy)))
        for uuid in eligible(previous,current,POLICY):
            pair = pending.pop(0)
            child = spawn(pair,uuid)
            if child is not None:
                children[pair] = child
                current['devices'].pop(uuid)
                print(now(),'Started','/'.join(pair),'on',uuid,flush=True)
        previous = current
        time.sleep(POLL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('train','baselines','eval-validation','eval-test'))
    parser.add_argument('names',nargs='*',metavar='ADAPTER')
    parser.add_argument('--smoke-steps',type=int)
    parser.add_argument('--max-gpus',type=int,choices=(1,2),default=2)
    parser.add_argument('--launch',action='store_true')
    args = parser.parse_args()
    names = list(dict.fromkeys(args.names))
    if any(n not in ADAPTERS+F30_NAMES for n in names) or (args.phase=='baselines' and names):
        parser.error('invalid adapter for this phase')
    if args.smoke_steps is not None and (args.phase!='train' or not 1<=args.smoke_steps<=2078):
        parser.error('smoke requires train and 1 through 2078 microsteps')
    names = names or F30_NAMES
    jobs = plan(args.phase,names,args.smoke_steps)
    if not args.launch:
        for pair in jobs:
            print(*pair)
        return
    if args.smoke_steps:
        jobs = [(v+'-'+str(time.time_ns()),d) for v,d in jobs]
    with lock(HERE/'.queue.lock') as lease:
        if lease is None:
            raise SystemExit('Another scheduler holds the study lock')
        launch(jobs,args.max_gpus)
    if any(status(p)['state']!='complete' for p in jobs):
        raise SystemExit('Incomplete Stage B jobs. See runs/<job>/<dataset>/status.json.')


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        def interrupt(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        execute(Path(sys.argv[2]),int(sys.argv[3]))
    else:
        main()
