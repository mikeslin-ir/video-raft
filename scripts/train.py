"""Answer-only and oracle-only LoRA SFT; both supervise answer tokens only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import gpu_list, positive
from utils.training import prepare_records, train


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', required=True)
    ap.add_argument('--validation', required=True)
    ap.add_argument('--setting', choices=['answer-only', 'oracle-only'], default='answer-only')
    ap.add_argument('--model', default='Qwen/Qwen3-8B')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpus', type=gpu_list)
    ap.add_argument('--preview', action='store_true', help='validate data and save messages/targets without loading a model')
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--learning-rate', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=positive, default=1)
    ap.add_argument('--gradient-accumulation-steps', type=positive, default=8)
    ap.add_argument('--max-length', type=positive, default=4096)
    ap.add_argument('--max-steps', type=int, default=-1)
    ap.add_argument('--lora-rank', type=positive, default=16)
    ap.add_argument('--lora-alpha', type=positive, default=32)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    ap.add_argument('--evidence-order', choices=['retrieval', 'shuffled'], default='retrieval')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', help='Trainer checkpoint directory, not final adapter directory')
    raw = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw)
    if args.epochs <= 0 or args.learning_rate <= 0 or not 0 <= args.lora_dropout < 1 or args.max_steps == 0 or args.max_steps < -1:
        ap.error('invalid epoch, learning-rate, dropout, or max-steps value')
    if args.gpus:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    # A fresh Python invocation with multiple GPUs launches DDP workers automatically.
    if args.gpus and len(args.gpus.split(',')) > 1 and 'LOCAL_RANK' not in os.environ and not args.preview:
        return subprocess.call([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                '--nproc_per_node', str(len(args.gpus.split(','))), str(Path(__file__).resolve()), *raw])
    try:
        destination = Path(args.out)
        if int(os.environ.get('RANK', '0')) == 0 and destination.exists() and any(destination.iterdir()) and not args.resume:
            raise ValueError('output directory must be empty unless resuming a checkpoint')
        if args.resume and not (Path(args.resume) / 'trainer_state.json').is_file():
            raise ValueError('--resume must point to a Trainer checkpoint with trainer_state.json')
        prepared = prepare_records(args)
        if args.preview:
            destination.mkdir(parents=True, exist_ok=True)
            for name, records in zip(('train', 'validation'), prepared):
                (destination / f'{name}_preview.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            print(f'Validated {len(prepared[0])} training and {len(prepared[1])} validation examples')
        else:
            train(args, prepared)
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
