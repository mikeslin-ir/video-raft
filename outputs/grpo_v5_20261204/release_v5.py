"""Recover v5 holder-release flags while the S7 controller lock is held."""
from contextlib import contextmanager
import fcntl
import json
import os
import signal
import socket
import time


def claim(flag, owner, study):
    # The private state file is a hard link to the published flag. Keeping it
    # on the release filesystem pins the inode, even if another study replaces the flag.
    if owner.exists():
        if flag.exists() and os.path.samestat(owner.lstat(),flag.lstat()):
            return True
        owner.unlink()
    if os.path.lexists(flag):
        return False
    with owner.open('x') as stream:
        st = os.fstat(stream.fileno())
        json.dump(dict(study=study, host=socket.gethostname(), pid=os.getpid(),
                       device=st.st_dev, inode=st.st_ino),stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(owner,flag)
    except FileExistsError:
        owner.unlink()
        return False
    return True


@contextmanager
def released(hw):
    flags = hw.HOLD/'release'
    study = hw.CODE.name
    owners = {card:flags/f'.{study}-gpu{card}.owner' for card in (2,3)}
    previous = {}
    stopping = False

    def terminate(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise SystemExit(128+signum)

    fd = os.open(flags,os.O_RDONLY|os.O_DIRECTORY)
    try:
        for sig in (signal.SIGTERM,signal.SIGINT):
            previous[sig] = signal.signal(sig,terminate)
        fcntl.flock(fd,fcntl.LOCK_EX)
        owned = []
        for card,owner in owners.items():
            if claim(flags/str(card),owner,study):
                owned.append(card)
            else:
                print(f'Skipping GPU {card}: foreign release flag',flush=True)
        os.fsync(fd)
        fcntl.flock(fd,fcntl.LOCK_UN)
        cards = {0,1}
        for card in owned:
            holder = hw.HOLD/'run'/(hw.UUIDS[card]+'.json')
            while True:
                try:
                    pid = hw.read(holder)['pid']
                except FileNotFoundError:
                    cards.add(card)
                    break
                try:
                    pids = hw.telemetry.observation(str(card))[1]
                except hw.telemetry.TELEMETRY_ERRORS:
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
        # Defer termination until cleanup and restoration of the original handlers.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM,signal.SIGINT})
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            for card,owner in owners.items():
                flag = flags/str(card)
                if owner.exists():
                    try:
                        if os.path.samestat(owner.lstat(),flag.lstat()):
                            flag.unlink()
                    except FileNotFoundError:
                        pass
                    owner.unlink()
            os.fsync(fd)
        finally:
            os.close(fd)
            for sig,handler in previous.items():
                signal.signal(sig,handler)
            signal.pthread_sigmask(signal.SIG_SETMASK,mask)
