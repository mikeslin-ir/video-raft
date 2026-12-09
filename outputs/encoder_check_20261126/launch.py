"""Plan by default. Run both feature jobs, followed by CPU evaluation for --stage all."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys

from common import COMMAND, DATA, HERE, MODELS, PYTHON, digest, environment, lock, read

# Planning assumptions only; measured throughput is written by each feature worker.
RATES = {'clip':80, 'siglip':20}


def plan(info, stage, gpu):
    for pool, counts in info['pools'].items():
        print(pool, json.dumps(counts))
    n = info['unique_frames']
    print(f'{n:,} unique saved frames per encoder.')
    if stage in ('features', 'all'):
        for index, name in enumerate(MODELS):
            card = index if gpu is None else gpu
            print(f'{name}: GPU {card}, estimate {n/RATES[name]/60:.1f} min '
                  f'at assumed {RATES[name]} images/s, plus admission and startup.')
    if stage in ('metrics', 'all'):
        print('CPU metrics estimate: 1–5 min (planning allowance), including 5,000 paired video resamples.')
    command = COMMAND.replace('--stage all', f'--stage {stage}')
    if gpu is not None:
        command += f' --gpu {gpu}'
    print(f'Launch from the repository root:\n{command}', flush=True)


def accepted():
    info = read(HERE / 'acceptance.json')
    if not info.get('pass') or digest(DATA / 'val.json') != info['manifest_sha256']:
        raise RuntimeError('Acceptance manifest mismatch')
    if info['code_sha256'] != {p.name:digest(p) for p in HERE.glob('*.py')}:
        raise RuntimeError('Code changed since CPU acceptance')
    return info


def worker(name, gpu):
    from admission import admit
    from features import Frozen, extract

    def make_encoder(key):
        if key != name:
            raise ValueError(key)
        os.environ['CUDA_VISIBLE_DEVICES'] = admit(gpu)
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected one visible admitted GPU')
        return Frozen(key, 'cuda:0')

    accepted()
    with lock(f'gpu-{gpu}'):
        extract(DATA, name, make_encoder)


def run_worker(name, gpu):
    with (HERE / (name + '.log')).open('a') as log:
        cmd = [PYTHON, '-B', '-u', str(HERE / 'launch.py'), '--stage', 'features', '--launch',
               '--gpu', str(gpu), '--worker', name]
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    environment()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=('features','metrics','all'))
    ap.add_argument('--gpu', type=int, choices=(0,1))
    ap.add_argument('--launch', action='store_true')
    ap.add_argument('--worker', choices=MODELS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        if not args.launch or args.stage != 'features' or args.gpu is None:
            ap.error('Worker requires an explicit feature launch and GPU')
        worker(args.worker, args.gpu)
        return
    info = accepted()
    plan(info, args.stage, args.gpu)
    if not args.launch:
        return
    if args.stage in ('features','all'):
        if args.gpu is None:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(run_worker, name, i) for i,name in enumerate(MODELS)]
                for future in futures:
                    future.result()
        else:
            for name in MODELS:
                run_worker(name, args.gpu)
    if args.stage in ('metrics','all'):
        if sys.executable != PYTHON:
            os.execv(PYTHON, [PYTHON, '-B', __file__, '--stage', 'metrics', '--launch'])
        from metrics import evaluate
        evaluate(DATA)
        print(f'Wrote {DATA}/metrics.json and {HERE}/REPORT.md')


if __name__ == '__main__':
    main()
