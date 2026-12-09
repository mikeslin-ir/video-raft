"""Pair admission, shared queue leases and worker-side physical binding. No holder writes."""
from contextlib import ExitStack
import fcntl
import time
from paths import *
from vendor import admission
from vendor.binding import bind_worker_device, device_env

CARDS = {0:'GPU-5a993571-e198-3959-4de1-0168c5e58192',1:'GPU-0a31960b-6d63-e64d-17c0-48450b642da6'}
admission.CARDS = CARDS

def pair(gpus):
    if gpus != '0,1':
        raise ValueError('Explicit --gpus 0,1 required')
    return (0,1)

def idle(i):
    return i in CARDS and admission.idle(i)

def leases(i):
    if i not in CARDS:
        raise ValueError(f'GPU {i} outside study allocation')
    return [ART/f'gpu-{i}.lock']

def reserve(cards,sample=idle,sleep=time.sleep):
    while True:
        if all(sample(i) for i in cards):
            sleep(60)
            if all(sample(i) for i in cards):
                stack = ExitStack()
                fds = {}
                try:
                    for i in cards:
                        fds[i] = []
                        for j,p in enumerate(leases(i)):
                            file = stack.enter_context((output(p) if j==0 else p).open('a+' if j==0 else 'rb'))
                            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            fds[i].append(file.fileno())
                    if all(sample(i) for i in cards):
                        return stack,fds
                except BlockingIOError:
                    pass
                except BaseException:
                    stack.close()
                    raise
                stack.close()
        print('Waiting for two idle polls and released leases on', cards, flush=True)
        sleep(60)

def require_worker():
    i = int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert i in pair(os.environ['BUDGET_PAIR'])
    leader = int(os.environ['BUDGET_LEADER'])
    assert os.path.samestat(os.fstat(leader),(ART/'chain.lock').stat())
    fcntl.flock(leader,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for fd,p in zip(map(int,os.environ['BUDGET_FDS'].split(',')),leases(i),strict=True):
        assert os.path.samestat(os.fstat(fd),p.stat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bind_worker_device(i,CARDS[i])
    if not idle(i):
        raise RuntimeError(f'GPU {i} busy at model load')
    return i
