"""Dry plan by default. Only admitted subprocesses may see a GPU."""
import argparse
from contextlib import ExitStack
import fcntl
import subprocess
import time
from study import *
from jobs import cells,fit_receipts

sys.path.insert(0,str(HERE.parent/'crossfit_b1_20261125'))
from admission import CARDS,idle
FOREIGN = HERE.parent/'cg_split_20261126'
QUEUE = HERE/'.queue.lock'
FOREIGN_LOCKS = (FOREIGN/'addon/.stage.lock',FOREIGN/'.queue.lock')
STAGES = ('embed','inputs','fit','eval','analyze')

def active_split():
    scripts = {FOREIGN/'launch.py',FOREIGN/'worker.py',FOREIGN/'addon/launch.py',FOREIGN/'addon/jobs.py'}
    found = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc/'cmdline').read_bytes().split(b'\0')
            if not Path(os.fsdecode(args[0])).name.startswith('python'):
                continue
            for arg in args[1:]:
                p = Path(os.fsdecode(arg))
                if p.name in ('launch.py','worker.py','jobs.py') and ((proc/'cwd').resolve()/p).resolve() in scripts:
                    found.append(proc.name)
                    break
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    return found

def lock(stack,path,mode='rb'):
    f = stack.enter_context(path.open(mode))
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f

def card_paths(index):
    return (HERE.parent/'clue_video_20261126/.runtime/gpu-locks'/CARDS[index],FOREIGN/f'.gpu-{index}.lock')

def guard(stack):
    pids = active_split()
    if pids:
        raise RuntimeError(f'Split launcher or worker alive: {pids}')
    try:
        return [lock(stack,p) for p in FOREIGN_LOCKS]
    except BlockingIOError:
        raise RuntimeError('Split/add-on scheduler or inherited worker lease is active') from None

def runtime():
    base = INPUT/'.runtime'
    ipc = HERE/'.ipc'
    ipc.mkdir(mode=0o700,exist_ok=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
               HF_HUB_CACHE=str(Path.home()/'.cache/huggingface/hub'),TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true',VLLM_NO_USAGE_STATS='1',
               CUDA_DEVICE_ORDER='PCI_BUS_ID',VLLM_WORKER_MULTIPROC_METHOD='spawn',
               TMPDIR='/proc/self/cwd/.ipc',VLLM_RPC_BASE_PATH='/proc/self/cwd/.ipc',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for k in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','VLLM_CACHE_ROOT','VLLM_CONFIG_ROOT','CUDA_CACHE_PATH',
              'HF_HOME','TORCH_HOME','MPLCONFIGDIR','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR',
              'FLASHINFER_WORKSPACE_BASE','NUMBA_CACHE_DIR'):
        env[k] = str(base/k.lower())
    for k in ('WORLD_SIZE','LOCAL_WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT'):
        env.pop(k,None)
    return env

def device_env(index, uuid):
    return dict(CUDA_VISIBLE_DEVICES=str(index), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                SOLVER_INPUT_GPU_UUID=uuid)

def bind_worker_device(index, uuid):
    # Parents already running can deliver the original single-UUID binding.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible not in (uuid, str(index)) or os.environ.get('SOLVER_INPUT_GPU_UUID') != uuid:
        raise ValueError('Invalid device binding')
    inventory = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True, timeout=15)
    devices = {}
    for row in inventory.splitlines():
        number, physical_uuid = (field.strip() for field in row.split(','))
        physical_index = int(number)
        if physical_index in devices or physical_uuid in devices.values():
            raise ValueError(f'Ambiguous GPU inventory: {row}')
        devices[physical_index] = physical_uuid
    if devices.get(index) != uuid:
        raise ValueError(f'GPU {index} expected {uuid}, nvidia-smi reported {devices.get(index)}')
    os.environ.update(device_env(index, uuid))

def run_cpu(file):
    subprocess.run([TRAIN_PY,'-Bu',str(HERE/file)],cwd=HERE,env=runtime(),check=True)

def gpu_jobs(stage):
    if stage=='embed':
        code = ("from retrieval import Corpus; d=Corpus().inventory(); "
                "print(d['missing_queries']+d['missing_docs'])")
        n = int(subprocess.check_output([TRAIN_PY,'-B','-c',code],cwd=HERE,env=runtime(),text=True))
        return [('embed',)] if n else []
    from prepare_inputs import verified_ready
    verified_ready()
    if stage=='fit':
        return [('fit',m) for m in MODELS[1:]]
    fit_receipts()
    return [('eval',*cell) for cell in cells()]

def dispatch(stage,limit,leader):
    with ExitStack() as stack:
        protection = guard(stack)
        queue = gpu_jobs(stage)
        active,first = {},{}
        while queue or active:
            for i,(child,job) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[i]
                if code==75:
                    queue.append(job)
                elif code:
                    raise RuntimeError(f'{job} exited {code}; see logs/')
            for i in CARDS:
                if len(active)>=limit or i in active:
                    continue
                eligible = [j for j in queue if j[0]!='fit' or i=={'nb-s42':2,'nb-s43':3}[j[1]]]
                if not eligible or not idle(i):
                    first.pop(i,None)
                    continue
                t = time.monotonic()
                if t-first.setdefault(i,t)<60:
                    continue
                first.pop(i)
                with ExitStack() as leases:
                    try:
                        files = [lock(leases,p) for p in card_paths(i)]
                    except BlockingIOError:
                        continue
                    if active_split():
                        raise RuntimeError('Split launcher or worker alive')
                    if not idle(i):
                        continue
                    job = eligible[0]
                    executable = VLLM_PY if stage=='eval' else TRAIN_PY
                    fds = tuple(f.fileno() for f in (leader,*protection,*files))
                    cmd = [executable,'-Bu',str(HERE/'launch.py'),'_worker',str(i),*map(str,fds),*job]
                    log = HERE/'logs'/('-'.join(job)+'.log')
                    log.parent.mkdir(exist_ok=True)
                    env = dict(runtime(), **device_env(i, CARDS[i]))
                    with log.open('ab') as f:
                        child = subprocess.Popen(cmd,cwd=HERE,env=env,pass_fds=fds,stdout=f,stderr=subprocess.STDOUT)
                    active[i] = child,job
                    queue.remove(job)
                    print('Admitted',job,i,CARDS[i],flush=True)
            if queue or active:
                time.sleep(60)

def worker(args):
    i = int(args[0])
    paths = (QUEUE,*FOREIGN_LOCKS,*card_paths(i))
    fds = [int(s) for s in args[1:1+len(paths)]]
    job = args[1+len(paths):]
    bind_worker_device(i, CARDS[i])
    for p,fd in zip(paths,fds):
        if not os.path.samestat(os.fstat(fd),p.stat()):
            raise RuntimeError('GPU lease mismatch')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active_split():
        raise RuntimeError('Split launcher or worker alive')
    if not idle(i):
        sys.exit(75)
    if job==['embed']:
        from retrieval import Corpus
        c = Corpus()
        c.embed()
        inv = c.inventory()
        assert not inv['missing_queries'] and not inv['missing_docs']
    elif job==['fit',{2:'nb-s42',3:'nb-s43'}[i]]:
        from jobs import fit
        fit(job[1])
    elif job[0]=='eval' and tuple(job[1:]) in cells():
        from jobs import evaluate
        evaluate(*job[1:])
    else:
        raise ValueError(job)

def main():
    cpu_only()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=(*STAGES,'all'),required=True)
    p.add_argument('--max-gpus',type=int,choices=(1,2),default=2)
    p.add_argument('--launch',action='store_true')
    a = p.parse_args()
    stages = STAGES if a.stage=='all' else [a.stage]
    for s in stages:
        print(s,{'embed':'missing query/document vectors only','inputs':'CPU frozen top-32 and solver manifests',
                 'fit':'nb-s42 on 2, nb-s43 on 3','eval':'18 cells after both fits, 27,660 requests',
                 'analyze':'CPU paired video-cluster bootstrap and S5 subsets'}[s],flush=True)
    if not a.launch:
        b = read(HERE/'budget.json')
        inv = read(HERE/'inventory.json')
        if 'embed' in stages:
            print(f"Preparation census: {inv['missing_docs']} missing clip and {inv['missing_queries']} missing query embeddings; {b['estimated_embed_gpu_h']:.2f} estimated GPU-h.")
        if 'fit' in stages:
            print(f"Per seed: {b['fit_examples_per_seed']} train presentations, {b['validation_examples_per_seed']} validation presentations, {b['fit_gpu_h_per_seed']:.2f} GPU-h.")
        if 'eval' in stages:
            for name,cell in b['per_model'].items():
                print(f"{name}: {cell['requests']} requests per model, {cell['mean_tokens']:.1f} mean tokens, {cell['gpu_h']:.2f} GPU-h per model.")
            print(f"Evaluation total: {b['eval_requests']} requests, {b['eval_gpu_h']:.2f} GPU-h.")
        if a.stage=='all':
            print(f"Total estimate from preparation: {b['total_gpu_h']:.2f} GPU-h.")
        print('Plan only. No driver queries or workers.')
        return
    with ExitStack() as stack:
        leader = lock(stack,QUEUE,'a')
        for s in stages:
            if s in ('embed','fit','eval'):
                dispatch(s,a.max_gpus,leader)
            else:
                run_cpu('prepare_inputs.py' if s=='inputs' else 'analysis.py')

if __name__=='__main__':
    if sys.argv[1:2]==['_worker']:
        worker(sys.argv[2:])
    else:
        main()
