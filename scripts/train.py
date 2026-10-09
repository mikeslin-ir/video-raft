"""Answer-only or evidence-plus-answer LoRA training for text and video."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import gpu_list, positive
from utils.training import prepare_records, train
from utils.video_cache import DEFAULT_VIDEO_CACHE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', required=True)
    ap.add_argument('--validation', help='optional held-out validation JSONL')
    ap.add_argument('--split', help='select training rows by split, e.g. train')
    ap.add_argument('--validation-split', help='select validation rows by split')
    ap.add_argument('--mode', choices=['answer-only', 'raft', 'evidence-answer'], default='answer-only',
                    help='raft: evidence plus answer; evidence-answer is a compatibility alias')
    ap.add_argument('--evidence-loss-weight', type=float, default=1.0,
                    help='weight of per-candidate binary evidence loss in raft mode')
    ap.add_argument('--model', default='Qwen/Qwen3-8B')
    ap.add_argument('--backend', choices=['text', 'video'], default='text')
    ap.add_argument('--evidence-pool')
    ap.add_argument('--video-fps', type=float, default=1.0)
    ap.add_argument('--video-max-frames', type=positive, default=6)
    ap.add_argument('--video-max-pixels', type=positive, default=131072)
    ap.add_argument('--video-cache-dir', default=str(DEFAULT_VIDEO_CACHE),
                    help='shared sampled/resized video cache directory')
    ap.add_argument('--no-video-cache', dest='video_cache_dir', action='store_const', const=None,
                    default=argparse.SUPPRESS, help='decode videos on every use')
    ap.add_argument('--include-captions', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpus', type=gpu_list)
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
    args = ap.parse_args(raw)
    if args.mode == 'evidence-answer':
        args.mode = 'raft'
    if args.epochs <= 0 or args.learning_rate <= 0 or not 0 <= args.lora_dropout < 1 or args.max_steps == 0 or args.max_steps < -1:
        ap.error('invalid epoch, learning-rate, dropout, or max-steps value')
    if not 0 <= args.warmup_ratio <= 1 or args.weight_decay < 0:
        ap.error('invalid warmup ratio or weight decay')
    if not 0 <= args.evidence_loss_weight < float('inf'):
        ap.error('--evidence-loss-weight must be finite and nonnegative')
    if args.validation_split and not args.validation:
        ap.error('--validation-split requires --validation')
    if args.backend == 'video':
        if not args.evidence_pool:
            ap.error('--backend video requires --evidence-pool')
        if not 0 < args.video_fps < float('inf') or args.video_max_frames < 4 or args.video_max_frames % 2 or args.video_max_pixels < 4096:
            ap.error('video FPS must be finite and positive, max frames even and >= 4, max pixels >= 4096')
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
