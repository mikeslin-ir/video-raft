"""Read-only driver telemetry and per-device admission for this study."""
from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from study import HERE, now

QUEUE_ENV = 'SOLVER_INPUT_QUEUE'
QUEUE_TAG = f'{QUEUE_ENV}={HERE}'.encode()


def queue_process(pid):
    # The worker and its vLLM subprocesses inherit the tag. Other users' /proc
    # entries are normally private. Live workers also hold an exclusive GPU lease.
    try:
        return QUEUE_TAG in Path(f'/proc/{int(pid)}/environ').read_bytes().split(b'\0')
    except (OSError, ValueError):
        return False


def mib(value):
    match = re.fullmatch(r'(\d+)\s+MiB', (value or '').strip())
    return int(match[1]) if match else None


def parse_xml(xml):
    root = ET.fromstring(xml)
    devices = {}
    # nvidia-smi -q (without -i) returns devices in natural GPU index order.
    for index, gpu in enumerate(root.findall('gpu')):
        uuid = gpu.findtext('uuid')
        if not uuid or not uuid.startswith('GPU-') or uuid in devices:
            raise ValueError('Unexpected or duplicate GPU UUID')
        used = mib(gpu.findtext('fb_memory_usage/used'))
        total = mib(gpu.findtext('fb_memory_usage/total'))
        processes = gpu.find('processes')
        known = processes is not None and not (processes.text or '').strip()
        records = []
        if processes is not None:
            for entry in processes:
                pid = entry.findtext('pid', '')
                if entry.tag != 'process_info' or not pid.isdigit():
                    known = False
                records.append(dict(pid=pid, name=entry.findtext('process_name'),
                                    memory_mib=mib(entry.findtext('used_memory'))))
        whole = gpu.findtext('mig_mode/current_mig', 'N/A') in ('Disabled', 'N/A', '[N/A]')
        devices[uuid] = dict(index=index, memory_mib=used, total_mib=total, processes=records,
                             pids=[r['pid'] for r in records], pci=gpu.get('id'), process_list_known=known,
                             whole_gpu=whole, idle=known and not records and used is not None
                             and used < 1000 and whole)
    if len(devices) != int(root.findtext('attached_gpus', '-1')):
        raise ValueError('Incomplete driver inventory')
    return devices


def snapshot():
    out = dict(time=now(), devices={})
    try:
        p = subprocess.run(['nvidia-smi', '-q', '-x'], text=True, capture_output=True, timeout=15)
        if p.returncode:
            raise ValueError((p.stderr or p.stdout).strip())
        out['devices'] = parse_xml(p.stdout)
        for device in out['devices'].values():
            for record in device['processes']:
                record['ours'] = queue_process(record['pid'])
    except (ValueError, OSError, subprocess.TimeoutExpired, ET.ParseError) as exc:
        out['error'] = str(exc)
    return out


@dataclass(frozen=True)
class Policy:
    allow_shared: bool = False
    min_free_gib: float = 40
    headroom_gib: float = 5
    gpus: tuple = ()

    def qualifies(self, gpu, device):
        if self.gpus and gpu not in self.gpus and str(device.get('index')) not in self.gpus:
            return False
        if not self.allow_shared:
            return device.get('idle', False)
        free = free_gib(device)
        return (device.get('whole_gpu') and device.get('process_list_known') and
                free is not None and free >= self.min_free_gib and
                not any(r.get('ours') for r in device['processes']))


def free_gib(device):
    used, total = device.get('memory_mib'), device.get('total_mib')
    if used is not None and total is not None and 0 <= used <= total and total > 0:
        return (total - used) / 1024


def memory_plan(device, headroom):
    free = free_gib(device)
    if free is None or not math.isfinite(headroom) or headroom < 0:
        return None
    total = device['total_mib'] / 1024
    budget = min(0.85 * total, free - headroom)
    if budget >= 30:
        return dict(gpu_memory_utilization=min(0.85, (free - headroom) / total),
                    free_gib_at_admission=free, total_gib=total, headroom_gib=headroom)


def eligible(previous, current, policy=Policy()):
    return sorted(g for g, s in current['devices'].items()
                  if policy.qualifies(g, s) and policy.qualifies(g, previous['devices'].get(g, {})))
