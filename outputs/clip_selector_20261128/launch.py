"""CPU controller with separate admitted query and vLLM workers."""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from statistics import median

from envstudy import HERE, ROOT, ART, BASE, INPUT, config, read, save, sha
from devices import Occupied, CARDS, idle, bind_worker_device, device_env

PY = '/data2/ccchu/envs/vts-vllm-bench/bin/python'
STAGES = ('warm','queries','noise','grpo','eval','analysis')
QUEUE = ART/'chain.lock'


def card_paths(i):
    return (HERE.parent/'clue_video_20261126/.runtime/gpu-locks'/CARDS[i],
            HERE.parent/'cg_split_20261126'/f'.gpu-{i}.lock')


def runtime(index):
    env = dict(os.environ,**device_env(index,CARDS[index]),PYTHONDONTWRITEBYTECODE='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR='/proc/self/cwd/ipc',
               VLLM_RPC_BASE_PATH='/proc/self/cwd/ipc',HF_HUB_CACHE=str(Path.home()/'.cache/huggingface/hub'))
    for k in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','CUDA_CACHE_PATH','TORCH_HOME','HF_HOME','MPLCONFIGDIR',
              'VLLM_CACHE_ROOT','VLLM_CONFIG_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR',
              'FLASHINFER_WORKSPACE_BASE','NUMBA_CACHE_DIR'):
        env[k] = str(ART/'runtime'/str(index)/k.lower())
    for k in ('WORLD_SIZE','LOCAL_WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT'):
        env.pop(k,None)
    return env


def checked_cards(arg):
    if arg!='2,3':
        raise ValueError('Only physical GPUs 2 and 3 together are supported')
    return tuple(CARDS)


class Pair:
    def __init__(self, connections, adapter):
        self.connections = connections
        self.sha = adapter

    def batch(self, method, rows, swap_workers=False):
        cut = (len(rows)+1)//2
        channels = []
        peers = self.connections[::-1] if swap_workers else self.connections
        for conn,part in zip(peers,(rows[:cut],rows[cut:])):
            if part:
                conn.send((method,part))
                channels.append(conn)
        return [v for c in channels for v in c.recv()]


def lease(stack,path,mode):
    f = stack.enter_context(path.open(mode))
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def finish_child(child):
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.terminate()
        child.wait()


@contextmanager
def admitted(kind,leader):
    (ART/'ipc').mkdir(mode=0o700,exist_ok=True)
    while True:
        if all(idle(i) for i in CARDS):
            time.sleep(60)
            if all(idle(i) for i in CARDS):
                with ExitStack() as stack:
                    try:
                        leases = {i:[lease(stack,p,'rb') for p in card_paths(i)] for i in CARDS}
                    except BlockingIOError:
                        continue
                    if not all(idle(i) for i in CARDS):
                        continue
                    peers = []
                    for i in CARDS:
                        parent,child = Pipe()
                        fds = [f.fileno() for f in (leader,*leases[i])]
                        cmd = [PY,'-Bu',str(HERE/'launch.py'),'_worker',kind,str(i),str(child.fileno()),*map(str,fds)]
                        try:
                            proc = subprocess.Popen(cmd,cwd=ART,env=runtime(i),pass_fds=(child.fileno(),*fds))
                        finally:
                            child.close()
                        stack.callback(finish_child,proc)
                        stack.callback(parent.close)
                        peers.append(parent)
                    status = [c.recv() for c in peers]
                    if status!=['ready','ready']:
                        continue
                    for c in peers:
                        c.send('start')
                    ready = [c.recv() for c in peers]
                    if 'busy' in ready:
                        continue
                    if kind=='queries':
                        if ready!=['done','done']:
                            raise RuntimeError(f'Query workers failed: {ready}')
                        yield None
                    else:
                        if len(set(ready))!=1 or ready[0]!=adapter_sha():
                            raise RuntimeError(f'Solver identity mismatch: {ready}')
                        try:
                            yield Pair(peers,ready[0])
                        finally:
                            for c in peers:
                                try:
                                    c.send(None)
                                except (OSError,EOFError):
                                    pass
                    return
        print('Waiting for both released cards to remain idle for 60 seconds',flush=True)
        time.sleep(60)


def worker(args):
    kind,index,pipe,*fds=args
    index=int(index)
    if kind not in ('queries','solver') or index not in CARDS:
        raise ValueError('Invalid worker request')
    bind_worker_device(index,CARDS[index])
    for p,fd in zip((QUEUE,*card_paths(index)),map(int,fds),strict=True):
        if not os.path.samestat(p.stat(),os.fstat(fd)):
            raise RuntimeError(f'Wrong lease for {p}')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with Connection(int(pipe)) as conn:
        if not idle(index):
            conn.send('busy')
            return
        conn.send('ready')
        try:
            if conn.recv()!='start':
                raise RuntimeError('Missing controller start')
        except EOFError:
            return
        if not idle(index):
            conn.send('busy')
            return
        if kind=='queries':
            from epoch_queries import encode_shard
            try:
                encode_shard(config(),index-2)
            except Occupied:
                conn.send('busy')
                return
            conn.send('done')
            return
        from solver import Solver
        try:
            solver = Solver()
        except Occupied:
            conn.send('busy')
            return
        conn.send(solver.sha)
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            if req is None:
                break
            conn.send(solver.batch(*req))


def adapter_sha():
    value=sha(BASE/'checkpoints/nb-s42/adapter/adapter_model.safetensors')
    if value!=config()['reward_adapter_sha256']:
        raise ValueError('Frozen adapter SHA differs from config')
    return value


def noise(out,cfg,cache):
    import torch
    from actions import rollout
    from envstudy import questions
    from features32 import Data
    from reward import Request, balanced
    rows = questions('train')
    uids = random.Random(cfg['seed']).sample(sorted(rows),32)
    orders = balanced(rows,cfg['seed'])
    data = Data('train')
    requests, edits = [], {}
    # Neutral logits yield reproducible one/two-clip arm-C swaps independent of training.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed'])
        for u in uids:
            ids = data.ids[data.uids.index(u)]
            edit = rollout(torch.zeros(len(ids)), 'C')[1]
            edits[u] = [ids[j] for j in edit.selected]
            for clips in (ids[:8],edits[u]):
                requests.append(Request('train',u,orders[u],tuple(clips),cfg['reward_adapter']))
    def measured(phase):
        path = out/f'noise-{phase}.json'
        if not path.exists():
            values = cache.fetch(requests,bypass=True,swap_workers=phase=='repeat')
            scores = {}
            for i,u in enumerate(uids):
                gold = chr(65+orders[u].index(rows[u]['answer']))
                scores[u] = dict(anchor=values[2*i][gold],edit=values[2*i+1][gold])
            save(path,scores)
        scores = read(path)
        if set(scores)!=set(uids):
            raise ValueError(f'Incomplete noise pass: {path}')
        return scores
    first, repeat = measured('first'), measured('repeat')
    anchor = {u:abs(first[u]['anchor']-repeat[u]['anchor']) for u in uids}
    def delta(scores,u):
        return scores[u]['edit']-scores[u]['anchor']
    jitter = {u:abs(delta(first,u)-delta(repeat,u)) for u in uids}
    med = median(jitter.values())
    result = dict(edits=edits,first=first,repeat=repeat,anchor_jitter=anchor,jitter=jitter,
                  anchor_jitter_median=median(anchor.values()),delta_jitter_median=med,tau=min(.2,2*med),
                  adapter=cache.engine.sha,frame=cache.stage.fingerprint('train'))
    save(out/'noise.json',result)
    print('Calibration anchor median, delta median, tau:', result['anchor_jitter_median'],med,result['tau'],flush=True)


def run_identity(cfg,frame,warm_out):
    ident = dict(cfg=cfg,weights=sha(warm_out/'best.pt'),adapter=adapter_sha(),
                 code={p.name:sha(p) for p in HERE.glob('*.py')},vendor=sha(HERE/'sources.json'),
                 frame={s:frame.fingerprint(s) for s in ('train','val','test')},
                 views=sha(INPUT/'views.json'),ranks=sha(INPUT/'ready.json'))
    tag = hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:16]
    return ART/'runs'/f"E1-{cfg['arm']}-{cfg['frame_stage']}-{tag}", ident


def run(args):
    from frames import FrameStage
    from features32 import prepare
    from warm import run as warm, warm_dir, completed
    from fit import fit
    from evaluate import evaluate, analyze, evaluation_stages
    from scores import Scores
    from epoch_queries import IncompleteQueries, prepared_vectors
    from envstudy import questions
    from reward import balanced
    cfg = config()
    for path,source in read(HERE/'sources.json').items():
        if sha(HERE/path)!=source['sha256']:
            raise ValueError(f'Changed vendored source {path}')
    if cfg['delta_deadzone']!='auto' or cfg['adv_std_floor']<=0 or cfg['batch_questions']<1:
        raise ValueError('Expected noise-calibrated reward and positive batch size / advantage floor')
    if cfg['arm'] not in ('A','B','C') or cfg['K']!=32 or cfg['recall_bonus']!=0 or cfg['epochs']<1 or cfg['val_every']<1:
        raise ValueError('Invalid selector configuration')
    if Path(ROOT/cfg['reward_adapter']).resolve()!=(BASE/'checkpoints/nb-s42/adapter').resolve():
        raise ValueError('Expected frozen nb-s42')
    stages = STAGES if args.stage=='chain' else (args.stage,)
    if 'eval' in stages or 'analysis' in stages:
        evaluation_stages(cfg)
    with ExitStack() as stack:
        leader = lease(stack,QUEUE,'a')
        warm_out = warm_dir(cfg['seed'],32)
        if 'warm' in stages:
            prepare()
            warm(cfg['seed'],cfg)
        if args.stage not in ('warm','queries'):
            frame = FrameStage(cfg['frame_stage'])
        if 'queries' in stages:
            rows = questions('train')
            try:
                for e in range(cfg['epochs']):
                    seed=cfg['seed']+e
                    prepared_vectors(sorted(rows),balanced(rows,seed),seed)
            except (FileNotFoundError,IncompleteQueries):
                with admitted('queries',leader):
                    pass
                for e in range(cfg['epochs']):
                    seed=cfg['seed']+e
                    prepared_vectors(sorted(rows),balanced(rows,seed),seed)
        if stages==('queries',):
            return
        if not completed(cfg['seed'],cfg):
            raise FileNotFoundError('Run E0 warm-up before solver stages')
        if stages==('warm',):
            return
        out,ident = run_identity(cfg,frame,warm_out)
        save(out/'identity.json',ident)
        print('Run directory',out,flush=True)
        needs = [s for s in ('noise','grpo','eval') if s in stages and
                 not (out/{'noise':'noise.json','grpo':'fit.json','eval':'eval.json'}[s]).exists()]
        if 'grpo' in needs and 'queries' not in stages:
            for e in range(cfg['epochs']):
                seed=cfg['seed']+e
                rows=questions('train')
                prepared_vectors(sorted(rows),balanced(rows,seed),seed)
        if 'grpo' in needs and 'noise' not in needs and not (out/'noise.json').is_file():
            raise FileNotFoundError('Run noise calibration before GRPO')
        if 'eval' in needs and 'grpo' not in needs and not (out/'fit.json').is_file():
            raise FileNotFoundError('Run GRPO before test evaluation')
        if needs:
            with admitted('solver',leader) as engine:
                cache=Scores(out,engine,frame)
                try:
                    if 'noise' in needs:
                        noise(out,cfg,cache)
                    if 'grpo' in needs:
                        fit(out,dict(cfg,delta_deadzone=read(out/'noise.json')['tau']),cache)
                    if 'eval' in needs:
                        evaluate(out,cfg,cache)
                finally:
                    cache.db.close()
        if 'analysis' in stages:
            analyze(out)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if sys.argv[1:2]==['_worker']:
        return worker(sys.argv[2:])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=(*STAGES,'chain'),default='chain')
    p.add_argument('--gpus',default='2,3')
    p.add_argument('--launch',action='store_true')
    args=p.parse_args()
    checked_cards(args.gpus)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('Controller requires CUDA_VISIBLE_DEVICES=""')
    if args.launch:
        run(args)
    else:
        print(args.stage, 'plan only. Warm and analysis use CPU. Queries and solver stages use GPUs 2 and 3.')
        from budget import estimate
        low, high = estimate()['total_hours']
        print(f'Two GPU estimate {low:.1f}–{high:.1f} h including grammar validation; excludes admission and solver startup.')
        print(f"CUDA_VISIBLE_DEVICES='' {PY} -Bu outputs/{HERE.name}/launch.py --stage chain --gpus 2,3 --launch")

if __name__=='__main__':
    main()
