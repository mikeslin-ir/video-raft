"""Prepare the shared Qwen3-VL sampled-frame cache without loading model weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.training import prepare_records
from utils.video_cache import DEFAULT_VIDEO_CACHE, cache_identity, cache_path


def prepare_clip(task):
    import torch
    from qwen_vl_utils import vision_process as vision
    from utils.video_sampling import sampled_video_reader
    torch.set_num_threads(1)
    ele, directory = task
    path = cache_path(directory, cache_identity(ele, 16))
    existed = path.is_file()
    with sampled_video_reader(directory):
        frames, _ = vision.fetch_video(ele, image_patch_size=16, return_video_metadata=True)
    return existed, path.stat().st_size, list(frames.shape)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--split')
    parser.add_argument('--validation')
    parser.add_argument('--validation-split')
    parser.add_argument('--evidence-pool', required=True)
    parser.add_argument('--video-fps', type=float, default=1.0)
    parser.add_argument('--video-max-frames', type=int, default=6)
    parser.add_argument('--video-max-pixels', type=int, default=131072)
    parser.add_argument('--video-cache-dir', default=str(DEFAULT_VIDEO_CACHE))
    parser.add_argument('--workers', type=int, default=2, help='parallel CPU processes')
    parser.add_argument('--limit', type=int, help='prepare only the first N unique clips for a smoke check')
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    if not 0 < args.video_fps < float('inf') or args.video_max_frames < 4 or args.video_max_frames % 2 or args.video_max_pixels < 4096:
        parser.error('FPS must be finite and positive, max frames even and >=4, max pixels >=4096')
    if args.validation_split and not args.validation:
        parser.error('--validation-split requires --validation')
    try:
        records = prepare_records(SimpleNamespace(**vars(args), train=args.data, backend='video',
            mode='answer-only', evidence_order='retrieval', seed=42, include_captions=False))
        unique = {}
        for split in records:
            for row in split:
                for message in row['messages']:
                    if not isinstance(message['content'], list):
                        continue
                    for item in message['content']:
                        if item['type'] == 'video':
                            unique.setdefault(json.dumps(item, sort_keys=True), item)
        clips = list(unique.values())[:args.limit]
        tasks = [(ele, args.video_cache_dir) for ele in clips]
        print(f'Preparing {len(tasks)} unique clips in {args.video_cache_dir}; workers={args.workers}', flush=True)
        start = time.perf_counter()
        hits = size = 0

        def consume(results):
            nonlocal hits, size
            for index, (existed, byte_count, shape) in enumerate(results, 1):
                hits += int(existed)
                size += byte_count
                if index == 1 or index % 25 == 0 or index == len(tasks):
                    print(f'[cache] {index}/{len(tasks)} clips; {hits} already present; '
                          f'{size / 2**30:.3f} GiB; last shape={shape}; '
                          f'{time.perf_counter() - start:.1f}s', flush=True)

        if args.workers == 1:
            consume(map(prepare_clip, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=multiprocessing.get_context('spawn')) as executor:
                consume(executor.map(prepare_clip, tasks, chunksize=1))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
