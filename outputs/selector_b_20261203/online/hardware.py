"""Owned release flags for online workers on physical GPUs 2 and 3."""
from contextlib import contextmanager
import fcntl
import json
import os
import socket
import stat
import tempfile
import time

from paths_b import require
from pilot_hardware import HOLD, holder, holder_common, process_start

CARDS = (2, 3)

@contextmanager
def flag_lock(directory):
    fd = os.open(directory/'release', os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)

def reclaim_stale(directory):
    """Called under flag_lock. Check both owners before removing either flag."""
    stale = []
    for card in CARDS:
        flag = directory/'release'/str(card)
        try:
            info = flag.lstat()
        except FileNotFoundError:
            continue
        require(stat.S_ISREG(info.st_mode), f'GPU release flag {flag} has unknown owner')
        try:
            owner = json.loads(flag.read_bytes())
        except (ValueError, OSError) as error:
            raise ValueError(f'Cannot verify owner of GPU release flag {flag}') from error
        require(isinstance(owner, dict) and isinstance(owner.get('host'), str)
                and type(owner.get('pid')) is int and owner['pid'] > 0,
                f'GPU release flag {flag} has invalid owner')
        host, pid = owner['host'], owner['pid']
        require(host == socket.gethostname(), f'GPU release flag {flag} belongs to host {host}, PID {pid}')
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            stale.append(flag)
        except (OverflowError, OSError) as error:
            raise ValueError(f'Cannot verify PID {pid} for GPU release flag {flag}') from error
        else:
            raise ValueError(f'GPU release flag {flag} belongs to live PID {pid} on {host}')
    for flag in stale:
        flag.unlink()

def check_release_flags(directory=HOLD):
    with flag_lock(directory):
        reclaim_stale(directory)

@contextmanager
def release(directory=HOLD):
    claimed = []
    seen = set()
    try:
        with flag_lock(directory):
            reclaim_stale(directory)
            # Publish complete owner records with exclusive creation, including to legacy queues.
            with tempfile.NamedTemporaryFile(dir=directory/'release') as record:
                record.write(json.dumps(dict(host=socket.gethostname(), pid=os.getpid())).encode())
                record.flush()
                owner_stat = os.fstat(record.fileno())
                for card in CARDS:
                    known = holder(card, directory)
                    if known:
                        seen.add(known)
                    flag = directory/'release'/str(card)
                    os.link(record.name, flag)
                    claimed.append(flag)
        consecutive = 0
        while consecutive < 2:
            ready = True
            for card in CARDS:
                known = holder(card, directory)
                if known:
                    seen.add(known)
                used, pids = holder_common.observation(str(card))
                ready &= not pids and used < 1000
            ready &= not any(process_start(pid) == ticks for pid, ticks in seen)
            consecutive = consecutive + 1 if ready else 0
            if consecutive < 2:
                time.sleep(2)
        yield
    finally:
        if claimed:
            with flag_lock(directory):
                for flag in claimed:
                    try:
                        if os.path.samestat(flag.lstat(), owner_stat):
                            flag.unlink()
                    except FileNotFoundError:
                        pass
