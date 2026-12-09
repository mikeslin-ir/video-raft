"""Recoverable per-card holder flags, scoped to this launcher's physical partition."""
from contextlib import contextmanager
import fcntl
import os
import signal
import time
import release_v5

class HolderDeadline(RuntimeError):
    pass

@contextmanager
def released(hw,timeout=120,requested=frozenset(range(4))):
    flags = hw.HOLD/'release'
    owned = {}
    cards = set(requested)-{2,3}
    fd = os.open(flags,os.O_RDONLY|os.O_DIRECTORY)
    def expired(*args):
        raise HolderDeadline
    def terminate(signum,frame):
        raise SystemExit(128+signum)
    old = {}
    try:
        for sig,fn in [(signal.SIGALRM,expired),(signal.SIGTERM,terminate),(signal.SIGINT,terminate)]:
            old[sig] = signal.signal(sig,fn)
        signal.setitimer(signal.ITIMER_REAL,timeout)
        fcntl.flock(fd,fcntl.LOCK_EX)
        for c in sorted(set(requested)&{2,3}):
            flag = flags/str(c)
            owner = flags/f'.{hw.CODE.name}-gpu{c}.owner'
            if release_v5.claim(flag,owner,hw.CODE.name):
                owned[c] = (flag,owner)
        os.fsync(fd)
        fcntl.flock(fd,fcntl.LOCK_UN)
        for c in owned:
            while True:
                try:
                    pid = hw.read(hw.HOLD/'run'/(hw.UUIDS[c]+'.json'))['pid']
                except FileNotFoundError:
                    cards.add(c)
                    break
                try:
                    pids = hw.telemetry.observation(str(c))[1]
                except hw.telemetry.TELEMETRY_ERRORS:
                    break
                if pids-{pid}:
                    break
                if pid not in pids:
                    cards.add(c)
                    break
                time.sleep(2)
        signal.setitimer(signal.ITIMER_REAL,0)
        yield cards
    except HolderDeadline as exc:
        raise TimeoutError('GPU holder release exceeded deadline') from exc
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT})
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            for flag,owner in owned.values():
                if owner.exists():
                    if flag.exists() and os.path.samestat(owner.lstat(),flag.lstat()):
                        flag.unlink()
                    owner.unlink()
            os.fsync(fd)
        finally:
            os.close(fd)
            for sig,handler in old.items():
                signal.signal(sig,handler)
            signal.pthread_sigmask(signal.SIG_SETMASK,mask)
