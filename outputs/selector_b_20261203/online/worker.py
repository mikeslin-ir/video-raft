"""Two physical workers under the S2 holder protocol and controller lock."""
import os
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from paths_b import ART, require, save, sha
from online.hardware import release
from online.freeze import LEDGER

def worker(rank, task, root, uri, amendment, args):
    card = (2,3)[rank]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(card)
    from access_b import install
    install()
    from regions import check_card
    import torch
    import torch.distributed as dist
    check_card(card)
    require(sha(LEDGER)==amendment, 'Worker amendment mismatch')
    with (root/f'{task}-gpu{card}.log').open('a',buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        if task=='reader':
            from online.reader import packet_inputs
            from score_worker import main
            packet = packet_inputs(root)
            main(root,'reader',card,packet['density'])
            return
        from online.fit import phase
        torch.cuda.set_device(0)
        torch.use_deterministic_algorithms(True)
        dist.init_process_group('nccl',init_method=uri,rank=rank,world_size=2,device_id=torch.device('cuda:0'))
        try:
            phase(task,root,*args)
        finally:
            dist.destroy_process_group()

def launch_workers(task, root, *args):
    import torch.multiprocessing as mp
    root.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    with release(), TemporaryDirectory(dir=ART) as tmp:
        ctx = mp.spawn(worker,args=(task,root,(Path(tmp)/'store').as_uri(),sha(LEDGER),args),nprocs=2,join=False)
        try:
            while not ctx.join():
                pass
        finally:
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            for p in ctx.processes:
                p.join(8)
                if p.is_alive():
                    p.kill()
                    p.join()
    seconds = monotonic()-start
    save(root/f'{task}-timing.json',dict(cards=[2,3],wall_seconds=seconds))
    print(task,root.relative_to(ART),f'{seconds:.1f} s on GPUs 2+3',flush=True)
