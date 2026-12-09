"""Fail closed, querying only the requested physical card."""
import subprocess
import time

UUID = {0:'GPU-5a993571-e198-3959-4de1-0168c5e58192',
        1:'GPU-0a31960b-6d63-e64d-17c0-48450b642da6'}


def busy(gpu, uuid):
    def query(field):
        return subprocess.check_output(
            ['nvidia-smi', '-i', uuid, field, '--format=csv,noheader,nounits'],
            text=True, timeout=15).strip()
    identity = query('--query-gpu=index,uuid')
    if [s.strip() for s in identity.split(',')] != [str(gpu), uuid]:
        raise RuntimeError(f'GPU identity mismatch: {identity!r}')
    # Any nonempty response (including an unknown status) denies admission.
    return bool(query('--query-compute-apps=pid'))


def admit(gpu, poll=busy, sleep=time.sleep):
    if gpu not in UUID:
        raise ValueError(f'Physical GPU {gpu} is forbidden')
    uuid = UUID[gpu]
    for attempt in (1, 2):
        if poll(gpu, uuid):
            raise RuntimeError(f'Physical GPU {gpu} busy on poll {attempt}')
        if attempt == 1:
            sleep(60)
    return uuid
