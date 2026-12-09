"""LoRA training for answer SFT, RAFT, independent selection, or oracle QA."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import positive
from utils.training import prepare_records, train
from utils.devices import visible_devices


def main(argv=None, stage=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', required=True)
    ap.add_argument('--validation', help='optional held-out validation JSONL')
    ap.add_argument('--split', help='select training rows by split, e.g. train')
    ap.add_argument('--max-train-samples', type=positive,
                    help='use the first N training rows after split filtering, for smoke tests')
    ap.add_argument('--validation-split', help='select validation rows by split')
    ap.add_argument('--mode', choices=[stage] if stage else ['answer-only', 'raft', 'evidence-answer', 'selector', 'oracle-qa'], default=stage or 'answer-only',
                    help='selector: independent candidate BCE; oracle-qa: gold-only answer CE; raft: evidence plus answer CE')
    ap.add_argument('--model', default='Qwen/Qwen3-8B')
    ap.add_argument('--backend', choices=['text', 'frames'], default='text')
    ap.add_argument('--image-max-pixels', type=positive, default=131072)
    ap.add_argument('--frame-layout', choices=['images', 'video'], default='images',
                    help='encode saved JPEGs independently or as a temporal sequence per clip')
    ap.add_argument('--out', required=True)
    ap.add_argument('--preview', action='store_true', help='validate data and save messages/targets without loading a model')
    ap.add_argument('--epochs', type=float, default=6)
    ap.add_argument('--learning-rate', type=float, default=1e-5)
    ap.add_argument('--batch-size', type=positive, default=1)
    ap.add_argument('--gradient-accumulation-steps', type=positive, default=8)
    ap.add_argument('--max-length', type=positive, default=4096)
    ap.add_argument('--max-steps', type=int, default=-1)
    ap.add_argument('--lora-rank', type=positive, default=64)
    ap.add_argument('--lora-alpha', type=positive, default=128)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--lr-scheduler', choices=['cosine', 'linear', 'constant'], default='cosine')
    ap.add_argument('--warmup-ratio', type=float, default=0.0)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    ap.add_argument('--evidence-order', choices=['retrieval', 'shuffled'], default='shuffled')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--logging-steps', type=positive, default=10,
                    help='log training metrics every N optimizer steps (default: 10)')
    ap.add_argument('--report-to', choices=['none', 'wandb'], default='none')
    ap.add_argument('--run-name', '--run_name', help='experiment name in W&B; launchers also use it as the output suffix')
    ap.add_argument('--resume', help='Trainer checkpoint directory, not final adapter directory')
    raw = list(sys.argv[1:] if argv is None else argv)
    if stage:
        raw += ['--mode', stage]
    args = ap.parse_args(raw)
    if args.mode == 'evidence-answer':
        args.mode = 'raft'
    if not all(math.isfinite(v) for v in (args.epochs, args.learning_rate, args.lora_dropout,
                                          args.warmup_ratio, args.weight_decay)):
        ap.error('training hyperparameters must be finite')
    if args.preview and args.resume:
        ap.error('--preview cannot be combined with --resume; use a fresh preview directory')
    if args.epochs <= 0 or args.learning_rate <= 0 or not 0 <= args.lora_dropout < 1 or args.max_steps == 0 or args.max_steps < -1:
        ap.error('invalid epoch, learning-rate, dropout, or max-steps value')
    if not 0 <= args.warmup_ratio <= 1 or args.weight_decay < 0:
        ap.error('invalid warmup ratio or weight decay')
    if args.validation_split and not args.validation:
        ap.error('--validation-split requires --validation')
    if args.image_max_pixels < 4096:
        ap.error('--image-max-pixels must be >= 4096')
    if args.backend == 'frames' or args.mode in ('selector', 'oracle-qa'):
        args.evidence_order = 'retrieval'
    try:
        devices = visible_devices()
    except ValueError as exc:
        ap.error(str(exc))
    try:
        # Validate the destination before spawning workers. Otherwise rank zero
        # can reject it while other ranks begin expensive model initialization.
        destination = Path(args.out)
        if int(os.environ.get('RANK', '0')) == 0 and destination.exists() and any(destination.iterdir()) and not args.resume:
            raise ValueError('output directory must be empty unless resuming a checkpoint')
        if args.resume and not (Path(args.resume) / 'trainer_state.json').is_file():
            raise ValueError('--resume must point to a Trainer checkpoint with trainer_state.json')
        if len(devices) > 1 and 'LOCAL_RANK' not in os.environ and not args.preview:
            return subprocess.call([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                    '--nproc_per_node', str(len(devices)), str(Path(__file__).resolve()), *raw])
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
