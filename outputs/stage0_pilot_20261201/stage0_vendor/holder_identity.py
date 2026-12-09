"""Study-specific holder release and admission for the audit."""
import argparse
import importlib.util
import os
import time
from contextlib import contextmanager
from pathlib import Path

from pilot_common import CODE, read, require
from stage0_vendor.admission import CARDS

HOLD = CODE.parent / 'gpu_hold'


def gpu_pair(value):
    if value != '2,3':
        raise argparse.ArgumentTypeError('Only physical GPUs 2,3 may be used')
    return (2, 3)


def telemetry():
    spec = importlib.util.spec_from_file_location('holder_common', HOLD / 'common.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return lambda index: api.observation(str(index))


def process_start(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def holder(index, directory, start=process_start):
    record = directory / 'run' / (CARDS[index] + '.json')
    try:
        entry = read(record)
    except (FileNotFoundError, ProcessLookupError):
        return None
    pid = entry['pid']
    require(type(pid) is int and pid > 0 and entry['uuid'] == CARDS[index], 'Invalid holder receipt')
    if start(pid) != entry['start_ticks']:
        return None
    proc = Path('/proc') / str(pid)
    try:
        tags = (proc/'environ').read_bytes().split(b'\0')
        argv = (proc/'cmdline').read_bytes().split(b'\0')
        require(proc.stat().st_uid == os.getuid() and b'GPU_HOLD=1' in tags and
                os.fsencode(directory/'hold.py') in argv and CARDS[index].encode() in argv,
                f'Unverified holder on GPU {index}')
    except (FileNotFoundError, ProcessLookupError):
        return None
    return pid, entry['start_ticks']


@contextmanager
def released(indices, directory=HOLD, observe=None, identify=holder, start=process_start, pause=time.sleep):
    require(tuple(indices) == (2, 3), 'Physical GPUs 2,3 required')
    observe = observe or telemetry()
    seen = {i:set() for i in indices}
    flags = []
    try:
        def inspect():
            ready = True
            for index in indices:
                used, pids = observe(index)
                known = identify(index, directory)
                if known:
                    seen[index].add(known)
                holders = {pid for pid, ticks in seen[index] if start(pid) == ticks}
                foreign = pids - holders
                require(not foreign, f'Foreign GPU process on {index}: {sorted(foreign)}')
                ready &= not pids and used < 1000
            return ready and not any(start(pid) == ticks for group in seen.values() for pid, ticks in group)

        inspect()
        for index in indices:
            flag = directory / 'release' / str(index)
            flags.append(flag)
            flag.touch()
        print('Requested holder release on 2,3', flush=True)
        while not inspect():
            pause(1)
        print('GPUs 2,3 admitted after holder exit and empty process lists', flush=True)
        yield
    finally:
        for flag in flags:
            flag.unlink(missing_ok=True)
        if flags:
            print('Removed release flags; holders re-armed on 2,3', flush=True)
