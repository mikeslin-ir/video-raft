"""One controlled process per admitted GPU. CPU/dry-run paths never enter here."""
from s7 import *
from contextlib import contextmanager
import ctypes
import fcntl
import importlib.util
import signal
import socket
import sqlite3
import subprocess
import time

HOLD = OUT/'gpu_hold'
UUIDS = ['GPU-5a993571-e198-3959-4de1-0168c5e58192','GPU-0a31960b-6d63-e64d-17c0-48450b642da6',
         'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a','GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a']
spec = importlib.util.spec_from_file_location('s7_hold',HOLD/'common.py')
telemetry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(telemetry)
telemetry.GPUS = dict(zip(map(str,range(4)),UUIDS))

@contextmanager
def controller():
    ART.mkdir(exist_ok=True,parents=True)
    with (ART/'controller.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        yield

@contextmanager
def released():
    owned = {}
    cards = {0,1}
    flags = HOLD/'release'
    # Coordinate with the existing holder manager and other studies.
    fd = os.open(flags,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        for card in (2,3):
            flag = flags/str(card)
            try:
                handle = flag.open('x')
            except FileExistsError:
                print(f'Skipping GPU {card}: release flag already exists',flush=True)
                continue
            owned[card] = handle
            json.dump(dict(study=CODE.name,host=socket.gethostname(),pid=os.getpid()),handle)
            handle.flush()
        fcntl.flock(fd,fcntl.LOCK_UN)
        # The holder receipt identifies its PID without reading process environments.
        for card in owned:
            while True:
                holder = HOLD/'run'/(UUIDS[card]+'.json')
                try:
                    pid = read(holder)['pid']
                except FileNotFoundError:
                    cards.add(card)
                    break
                try:
                    pids = telemetry.observation(str(card))[1]
                except telemetry.TELEMETRY_ERRORS:
                    print(f'Skipping GPU {card}: holder telemetry unavailable',flush=True)
                    break
                if pids - {pid}:
                    print(f'Skipping GPU {card}: foreign process present',flush=True)
                    break
                if pid not in pids:
                    cards.add(card)
                    break
                time.sleep(2)
        yield cards
    finally:
        fcntl.flock(fd,fcntl.LOCK_EX)
        for card,handle in owned.items():
            flag = flags/str(card)
            try:
                if os.path.samestat(os.fstat(handle.fileno()),flag.lstat()):
                    flag.unlink()
            except FileNotFoundError:
                pass
            finally:
                handle.close()
        os.close(fd)

def clear(card,owner=None):
    try:
        used,pids = telemetry.observation(str(card))
        return not(pids-{owner}) and (used<1000 or owner in pids)
    except telemetry.TELEMETRY_ERRORS:
        return False

def guard(card):
    parent = int(os.environ.get('S7_CONTROLLER','0'))
    check(parent>1 and os.getppid()==parent and (ART/'controller.lock').read_text()==str(parent),
          'Worker requires active launcher')
    check(ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==parent,'Controller exited')
    check(os.environ.get('CUDA_VISIBLE_DEVICES')==str(card) and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and
          0<=card<4,'Invalid GPU environment')
    if not clear(card,os.getpid()):
        raise SystemExit(75)
    import torch
    check(torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
          ==UUIDS[card].removeprefix('GPU-'),'GPU UUID mismatch')

def launch_workers(stage,task,work,cards):
    """Recreate the queue from missing receipts on each invocation. Return abandoned work to surviving workers."""
    if not work:
        return
    root = ART/stage
    root.mkdir(parents=True,exist_ok=True)
    dbpath = root/(task+'-queue.sqlite')
    from s7_encoders import PYTHON
    interpreter = sys.executable if task=='reader' else PYTHON[task]
    procs = {}
    candidates = set(cards)
    def stop(p):
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
        p.wait()
    with sqlite3.connect(dbpath,timeout=60) as db:
        db.execute('drop table if exists jobs')
        db.execute('create table jobs(id integer primary key,payload text,owner integer,done integer default 0)')
        db.executemany('insert into jobs(payload) values(?)',[(json.dumps(j),) for j in work])
        db.commit()
        try:
            while procs or db.execute('select 1 from jobs where done=0 limit 1').fetchone():
                if not procs:
                    for i in sorted(candidates):
                        if not clear(i):
                            print(f'Skipping GPU {i}: busy or telemetry unavailable',flush=True)
                            continue
                        env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(i),
                                   S7_CONTROLLER=str(os.getpid()))
                        with (root/f'{task}-gpu{i}.log').open('a') as f:
                            procs[i] = subprocess.Popen([interpreter,'-Bu',CODE/'worker.py',stage,task,str(i)],
                                                        env=env,stdout=f,stderr=subprocess.STDOUT)
                    check(procs,'No admissible GPUs for unfinished '+task+' work')
                time.sleep(2)
                for i,p in list(procs.items()):
                    rc = p.poll()
                    if rc not in (0,75) and clear(i,p.pid):
                        if rc is None:
                            continue
                        raise ValueError(f'Worker failed: {root}/{task}-gpu{i}.log (exit {rc})')
                    stop(p)
                    del procs[i]
                    with db:
                        requeued = db.execute('update jobs set owner=null where owner=? and done=0',(i,)).rowcount
                    if rc!=0:
                        candidates.discard(i)
                        print(f'Skipping GPU {i}: lost admission, requeued {requeued} unfinished jobs',flush=True)
        finally:
            for p in procs.values():
                stop(p)
