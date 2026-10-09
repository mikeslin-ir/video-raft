"""Evaluate base or adapter solvers on prepared text or video evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import load_examples
from utils.prompting import build_prompt
from utils.metrics import score


def gpu_list(value):
    if not re.fullmatch(r'\d+(,\d+)*', value):
        raise argparse.ArgumentTypeError('use comma-separated GPU indices, e.g. 0,1')
    ids = [str(int(x)) for x in value.split(',')]
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError('GPU indices must be unique')
    return ','.join(ids)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--run-name', '--run_name', help='run label recorded in config; launchers use it as the output suffix')
    ap.add_argument('--out', help='new or empty output directory')
    ap.add_argument('--mode', choices=['answer-only', 'raft'], default='answer-only')
    ap.add_argument('--backend', choices=['text', 'video'], default='text')
    ap.add_argument('--evidence-pool', help='JSONL mapping clip_id to clip_path for the video backend')
    ap.add_argument('--video-fps', type=float, default=1.0)
    ap.add_argument('--video-max-frames', type=positive, default=32)
    ap.add_argument('--video-max-pixels', type=positive, default=131072)
    ap.add_argument('--include-captions', action='store_true')
    ap.add_argument('--constrained-decoding', action=argparse.BooleanOptionalAction, default=False,
                    help='restrict generated answers/evidence to the valid output grammar')
    ap.add_argument('--adapter', help='saved LoRA adapter directory')
    ap.add_argument('--model', default='Qwen/Qwen3-8B')
    ap.add_argument('--gpus', type=gpu_list, help='physical CUDA indices, e.g. 0,1; otherwise inherit CUDA_VISIBLE_DEVICES')
    ap.add_argument('--parallelism', choices=['data', 'model'], default='data',
                    help='data: one replica per explicitly selected GPU; model: one automatically placed model')
    ap.add_argument('--num-shards', type=positive, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--shard-index', type=int, default=0, help=argparse.SUPPRESS)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--validate-only', action='store_true')
    modes.add_argument('--preview', action='store_true')
    ap.add_argument('--expected-evidence', type=positive)
    ap.add_argument('--split')
    ap.add_argument('--limit', type=positive)
    ap.add_argument('--batch-size', type=positive, default=1)
    ap.add_argument('--max-input-tokens', type=positive, default=16384)
    ap.add_argument('--max-new-tokens', type=positive, help='default: 16 for answer-only, 128 for raft')
    ap.add_argument('--evidence-order', choices=['retrieval', 'shuffled'], default='shuffled')
    ap.add_argument('--seed', type=int, default=42)
    return ap


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    if args.max_new_tokens is None:
        args.max_new_tokens = 128 if args.mode == 'raft' else 16
    if not args.validate_only and not args.out:
        ap.error('--out is required for preview and inference')
    # Set visibility before the inference backend imports torch or initializes CUDA.
    if args.gpus is not None:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    try:
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError('invalid shard index')
        if args.backend == 'video':
            if not args.evidence_pool:
                raise ValueError('--evidence-pool is required for video input')
            if not 0 < args.video_fps < float('inf') or args.video_max_frames < 4 or args.video_max_frames % 2 or args.video_max_pixels < 4096:
                raise ValueError('video FPS must be finite and positive, max frames even and >= 4, max pixels >= 4096')
        examples = load_examples(args.data, args.expected_evidence, args.split)
        if args.limit:
            examples = examples[:args.limit]
        examples = examples[args.shard_index::args.num_shards]
        if not examples:
            raise ValueError('no selected questions')
        if args.backend == 'video':
            from utils.video_inference import load_pool, build_video_prompt
            pool = load_pool(args.evidence_pool)
            for row in examples:
                build_video_prompt(row, pool, args)
        if args.validate_only:
            print(json.dumps({'num_examples': len(examples), 'num_labeled': sum(r.get('answer') is not None for r in examples),
                              'evidence_counts': sorted({len(r['evidence']) for r in examples})}, indent=2))
            return 0
        destination = Path(args.out)
        if destination.exists() and any(destination.iterdir()):
            raise ValueError('output directory must be empty; choose a new --out to preserve existing results')
        destination.mkdir(parents=True, exist_ok=True)
        if args.preview:
            with (destination / 'prompts.jsonl').open('w') as handle:
                for row in examples:
                    messages, order = (build_video_prompt(row, pool, args) if args.backend == 'video' else
                                       build_prompt(row, args.evidence_order, args.seed, args.mode))
                    handle.write(json.dumps({'uid': row['uid'], 'messages': messages, 'evidence_order': order}) + '\n')
            print(f'Wrote {len(examples)} prompt previews to {destination}')
            return 0
        if args.parallelism == 'data' and args.gpus and ',' in args.gpus:
            from utils.parallel_eval import generate_parallel as generate
        elif args.backend == 'video':
            from utils.video_inference import generate
        else:
            from utils.inference import generate
        config = {**vars(args), 'input_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'enable_thinking': False,
                  'do_sample': False, 'status': 'running', 'timezone': 'Asia/Taipei'}
        if args.backend == 'video':
            config['evidence_pool_sha256'] = hashlib.sha256(Path(args.evidence_pool).read_bytes()).hexdigest()
        write_json(destination / 'run_config.json', config)
        rows = []
        try:
            with (destination / 'predictions.jsonl').open('w') as handle:
                for row in generate(examples, args):
                    handle.write(json.dumps(row) + '\n')
                    handle.flush()
                    rows.append(row)
            metrics = score(rows)
            write_json(destination / 'metrics.json', metrics)
        except Exception as error:
            write_json(destination / 'run_config.json', {**config, 'status': 'failed', 'error': str(error),
                       'runtime': getattr(args, 'runtime', {})})
            raise
        write_json(destination / 'run_config.json', {**config, 'status': 'complete', 'runtime': args.runtime})
        print(json.dumps(metrics, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
