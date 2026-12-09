"""T2 uses the A3 per-card lease files and V5 controller check."""
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
from t2_common import ART, OUT

def v5_active():
    root = OUT/'grpo_v5_20261204'
    for p in Path('/proc').glob('[0-9]*'):
        try:
            cmd = (p/'cmdline').read_bytes().split(b'\0')
            args = [os.fsdecode(a) for a in cmd if a]
            if any(str(root)+'/' in a for a in args if a.endswith(('.py','.sh'))) or (
                (p/'cwd').resolve()==root and any(a.endswith(('.py','.sh')) for a in args)):
                return True
        except (OSError,RuntimeError):
            continue
    return False

@contextmanager
def reserve(cards,root=ART):
    directory = root/'gpu-locks'
    directory.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        for card in sorted(cards):
            f = stack.enter_context((directory/str(card)).open('a+'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def reclaim(hw):
    import fcntl
    import signal
    flags=hw.HOLD/'release'
    fd=os.open(flags,os.O_RDONLY|os.O_DIRECTORY)
    mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT})
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        for c in (2,3):
            owner,flag=flags/f'.{hw.CODE.name}-gpu{c}.owner',flags/str(c)
            if owner.exists():
                if flag.exists() and os.path.samestat(owner.lstat(),flag.lstat()):
                    flag.unlink()
                owner.unlink()
        os.fsync(fd)
    finally:
        os.close(fd)
        signal.pthread_sigmask(signal.SIG_SETMASK,mask)

