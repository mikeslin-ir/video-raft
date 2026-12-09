"""Independent evaluation replicas with disjoint question shards."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .devices import visible_devices


def merge_predictions(examples, shard_paths):
    expected = [row['uid'] for row in examples]
    rows = {}
    for path in shard_paths:
        with Path(path).open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['uid'] in rows:
                    raise ValueError(f"duplicate prediction: {row['uid']}")
                rows[row['uid']] = row
    if set(rows) != set(expected):
        raise ValueError('worker predictions do not match the selected question IDs')
    return [rows[uid] for uid in expected]


def generate_parallel(examples, args):
    devices = visible_devices()[:len(examples)]
    workers = []
    logs = []
    began = time.perf_counter()
    try:
        for rank, gpu in enumerate(devices):
            out = Path(args.out).resolve() / 'workers' / f'gpu_{gpu}'
            out.parent.mkdir(parents=True, exist_ok=True)
            log = (out.parent / f'gpu_{gpu}.log').open('w')
            logs.append(log)
            settings = {**vars(args), 'out': str(out),
                        'parallelism': 'model', 'num_shards': len(devices), 'shard_index': rank}
            command = [sys.executable, '-u', str(Path(__file__).resolve().parents[1] / 'scripts/evaluate.py')]
            for key, value in settings.items():
                if key == 'runtime' or value is None or value is False:
                    continue
                command.append('--' + key.replace('_', '-'))
                if value is not True:
                    command.append(str(value))
            env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': gpu,
                   'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', '1')}
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            workers.append((process, out))
            print(f'GPU {gpu}: {len(examples[rank::len(devices)])} questions; log={log.name}', flush=True)
        last_report = 0
        last_counts = None
        while True:
            states = [process.poll() for process, _ in workers]
            for state, (_, out) in zip(states, workers):
                if state not in (None, 0):
                    raise RuntimeError(f'evaluation worker failed ({state}); see {out.parent / (out.name + ".log")}')
            if all(state == 0 for state in states):
                break
            if time.monotonic() - last_report >= 30:
                counts = []
                for _, out in workers:
                    path = out / 'predictions.jsonl'
                    counts.append(len(path.read_text().splitlines()) if path.exists() else 0)
                if counts != last_counts:
                    print(f'Completed {sum(counts)}/{len(examples)} questions; per-worker={counts}', flush=True)
                    last_counts = counts
                last_report = time.monotonic()
            time.sleep(0.2)
        rows = merge_predictions(examples, [out / 'predictions.jsonl' for _, out in workers])
        print(f'Completed {len(rows)}/{len(examples)} questions; merged all worker predictions', flush=True)
        args.runtime = {'parallelism': 'data', 'worker_count': len(workers),
                        'wall_seconds': time.perf_counter() - began,
                        'workers': [json.loads((out / 'run_config.json').read_text()) for _, out in workers]}
        yield from rows
    finally:
        for process, _ in workers:
            if process.poll() is None:
                process.terminate()
        for process, _ in workers:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
