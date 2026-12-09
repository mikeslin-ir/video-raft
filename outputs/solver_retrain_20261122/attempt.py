"""Persist one failure with the diagnostic from this attempt's worker/engine log."""
import re

from gpu_policy import snapshot
from study import now

MEMORY_ERROR = re.compile(
    r'CUDA (?:error:\s*)?(?:out of memory|OOM\b)|CUDA_ERROR_OUT_OF_MEMORY|torch\.(?:cuda\.)?OutOfMemoryError'
    r'|less than desired GPU memory utilization|No available memory for the cache blocks'
    r'|larger than the available KV cache memory', re.I)


def failure(out, status, error, returncode=None):
    telemetry = snapshot()
    device = telemetry['devices'].get(status.get('gpu'), {})
    neighbors = ([r for r in device['processes'] if not r.get('ours')]
                 if device.get('process_list_known') else None)
    diagnostic = next((line for line in error.splitlines() if MEMORY_ERROR.search(line)), None)
    log = out / 'worker.log'
    if diagnostic is None and log.exists() and 'log_offset' in status:
        with log.open('rb') as f:
            f.seek(status['log_offset'])
            for raw in f:
                line = raw.decode(errors='replace').strip()
                if MEMORY_ERROR.search(line):
                    diagnostic = line
                    break
    record = dict(at=now(), attempt=status.get('attempts'), gpu=status.get('gpu'), error=error,
                  returncode=returncode, admission=status.get('admission'), neighbors=neighbors,
                  telemetry_time=telemetry.get('time'))
    if neighbors is None:
        record['telemetry_error'] = telemetry.get('error') or 'GPU process list unavailable'
    failures = status.get('failures', []) + [record]
    retry = len(failures) < 2 and not status.get('smoke')
    changes = {}
    if diagnostic:
        record.update(kind='oom', diagnostic=diagnostic)
        retry = not status.get('smoke') and not any(f.get('kind') == 'oom' for f in failures[:-1])
        if retry:
            changes['retry_headroom_gib'] = status.get('admission', {}).get('headroom_gib', 5) + 3
    return dict(state='retry' if retry else 'failed', failures=failures, finished=now(), **changes)
