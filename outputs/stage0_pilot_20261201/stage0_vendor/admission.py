"""Read-only, index-scoped telemetry. Unknown telemetry fails admission."""
import subprocess
import time
from xml.etree import ElementTree

CARDS = {2: 'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a',
         3: 'GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a'}
FOLD_GPU = {0: 2, 1: 3}
POLL = 60


def idle_xml(index, xml):
    devices = ElementTree.fromstring(xml).findall('gpu')
    if index not in CARDS or len(devices) != 1:
        return False
    gpu, = devices
    processes = gpu.find('processes')
    memory = gpu.findtext('fb_memory_usage/used', '').split()
    return (gpu.findtext('uuid') == CARDS[index]
            and processes is not None and not len(processes) and not (processes.text or '').strip()
            and gpu.findtext('utilization/gpu_util', '').split() == ['0', '%']
            and gpu.findtext('mig_mode/current_mig') in ('Disabled', 'N/A', '[N/A]')
            and len(memory) == 2 and memory[0].isdigit() and memory[1] == 'MiB'
            and int(memory[0]) < 1000)


def idle(index):
    if index not in CARDS:
        return False
    try:
        result = subprocess.run(['nvidia-smi', '-q', '-x', '-i', str(index)], capture_output=True,
                                check=True, text=True, timeout=15)
        return idle_xml(index, result.stdout)
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError):
        return False


def wait_idle(index, sample=idle, sleep=time.sleep):
    if index not in CARDS:
        raise ValueError(index)
    previous = False
    while True:
        current = sample(index)
        if previous and current:
            return
        previous = current
        sleep(POLL)
