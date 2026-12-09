"""GPU identities, read-only admission checks, and holder state."""
import fcntl
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "gpu_hold"
GPUS = {
    "2": "GPU-e69a76c6-8cdb-428a-1101-c451cea6838a",
    "3": "GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a",
}
QUEUES = ("solver_inputs_20261121", "solver_retrain_20261122")
PYTHON = "/home/ccchu/miniconda3/envs/video-raft/bin/python"


def index_for(value):
    for index, uuid in GPUS.items():
        if value in (index, uuid):
            return index
    raise ValueError(f"GPU outside allowlist: {value}")


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def save(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


@contextmanager
def exclusive(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Already running ({path.name})") from None
        yield


def start_ticks(pid):
    # /proc/PID/stat field 2 is parenthesized and can contain spaces or ')'.
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def queue_has_lease(uuid):
    """Observe flock ownership without acquiring a lock or creating queue files."""
    keys = set()
    for queue in QUEUES:
        path = ROOT.parent / queue / ".runtime" / "gpu-locks" / uuid
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        keys.add((os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino))
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if fields[1] == "FLOCK":
            major, minor, inode = fields[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) in keys:
                return True
    return False


def smi(uuid, *args):
    return subprocess.run(["nvidia-smi", "-i", uuid, *args], check=True,
                          capture_output=True, text=True, timeout=8).stdout


def observation(index):
    """Return (used MiB, set of all GPU client PIDs). Fail closed on unknown data."""
    uuid = GPUS[index]
    if queue_has_lease(uuid):
        raise ValueError("experiment queue holds GPU lease")
    identity = smi(uuid, "--query-gpu=index,uuid", "--format=csv,noheader").strip()
    if [v.strip() for v in identity.split(",")] != [index, uuid]:
        raise ValueError("GPU index/UUID mapping changed")
    root = ET.fromstring(smi(uuid, "-q", "-x"))
    gpus = root.findall("gpu")
    if len(gpus) != 1 or gpus[0].findtext("uuid") != uuid:
        raise ValueError("unexpected GPU in telemetry")
    gpu = gpus[0]
    if gpu.findtext("mig_mode/current_mig", "N/A") not in ("Disabled", "N/A", "[N/A]"):
        raise ValueError("whole GPU unavailable")
    used = re.fullmatch(r"(\d+)\s+MiB", (gpu.findtext("fb_memory_usage/used") or "").strip())
    clients = gpu.find("processes")
    if not used or clients is None or (clients.text or "").strip():
        raise ValueError("unknown GPU memory or process list")
    pids = set()
    for entry in clients:
        pid = entry.findtext("pid", "")
        if entry.tag != "process_info" or not pid.isdigit() or int(pid) <= 0:
            raise ValueError("unknown GPU process")
        pids.add(int(pid))
    return int(used[1]), pids


TELEMETRY_ERRORS = (ValueError, OSError, subprocess.SubprocessError, ET.ParseError)
