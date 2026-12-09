"""Caption existing MERIT JPEG windows with resumable per-GPU workers."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def belongs_to_shard(clip_id: str, shard_index: int, num_shards: int) -> bool:
    """Assign a clip to a stable shard independently of discovery order."""
    digest = hashlib.sha256(clip_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_shards == shard_index


def load_model(model_name: str, attention: str | None):
    if 'molmo2' in model_name.lower():
        import torch
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
        if not torch.cuda.is_available():
            raise RuntimeError(
                f'CUDA is unavailable: torch={torch.__version__}, built CUDA={torch.version.cuda}. '
                'Install the pinned CUDA 12.6 PyTorch build; refusing CPU captioning.')
        from transformers import AutoProcessor, AutoModelForImageTextToText
        started = time.monotonic()
        print(f'[PID {os.getpid()}] Loading {model_name}; GPUs='
              f'{os.environ.get("CUDA_VISIBLE_DEVICES", "all")}, '
              f'CPU threads={torch.get_num_threads()}', flush=True)
        # Each worker sees only its assigned physical GPU as logical cuda:0.
        kwargs = dict(trust_remote_code=True, device_map={'': 'cuda:0'}, dtype=torch.bfloat16)
        if attention:
            kwargs['attn_implementation'] = attention
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs).eval()
        print(f'[PID {os.getpid()}] Model loaded in {time.monotonic()-started:.1f}s; '
              f'device map={getattr(model, "hf_device_map", {})}. Loading processor...', flush=True)
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        processor.tokenizer.padding_side = 'left'
        print(f'[PID {os.getpid()}] Processor ready; starting captions', flush=True)
        return model, processor
    try:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            f"Could not import Qwen3-VL using {sys.executable}: {exc}"
        ) from exc
    kwargs: dict[str, Any] = {"device_map": "auto", "dtype": "auto"}
    if attention:
        kwargs["attn_implementation"] = attention
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    return model, processor


def append_results(output_path, records, captions, model_name, fps, prompt):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output_file:
        for record, caption in zip(records, captions):
            output_file.write(json.dumps({
                **record, "caption": caption, "model": model_name,
                "sampling_fps": fps, "prompt": prompt, "status": "complete",
            }, ensure_ascii=False) + "\n")
        output_file.flush()
        os.fsync(output_file.fileno())


def launch_gpu_workers(devices: list[str], arguments: list[str]) -> None:
    """Run isolated model replicas with stable, resumable per-GPU shards."""
    children = []
    try:
        for index, device in enumerate(devices):
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = device
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()), *arguments,
                "--num-shards", str(len(devices)), "--shard-index", str(index),
            ]
            print(f"Launching shard {index}/{len(devices)} on GPU {device}", flush=True)
            children.append(subprocess.Popen(command, env=environment))
        while True:
            statuses = [child.poll() for child in children]
            for index, status in enumerate(statuses):
                if status is not None and status != 0:
                    raise RuntimeError(f"Caption worker {index} exited with status {status}")
            if all(status is not None for status in statuses):
                return
            time.sleep(0.2)
    finally:
        # Stop siblings on failure or Ctrl+C; saved batches remain resumable.
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--manifest')
    ap.add_argument('--frame-dir')
    ap.add_argument('--output')
    ap.add_argument('--output-dir')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--prompt')
    ap.add_argument('--prompt-file')
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--caption-frames', type=int, help='uniform frames per window; default uses all saved frames')
    ap.add_argument('--molmo-max-crops', type=int, help='Molmo2 crop budget per image; default uses model settings')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--max-new-tokens', type=int, default=2048)
    ap.add_argument('--max-clips', type=int)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--attn-implementation', choices=['sdpa', 'flash_attention_2'])
    args = ap.parse_args()
    if min(args.batch_size, args.num_shards, args.max_new_tokens) < 1:
        ap.error('batch size, shards and token limit must be positive')
    if any(v is not None and v < 1 for v in (args.caption_frames, args.molmo_max_crops)):
        ap.error('caption frames and crop budget must be positive')
    if args.molmo_max_crops is not None and 'molmo2' not in args.model.lower():
        ap.error('--molmo-max-crops requires Molmo2')
    if not 0 <= args.shard_index < args.num_shards:
        ap.error('invalid shard index')
    if args.max_clips is not None and args.max_clips < 1:
        ap.error('--max-clips must be positive')
    if __package__:
        from . import merit_captioning
    else:
        import merit_captioning
    merit_captioning.run(args, sys.modules[__name__])


if __name__ == '__main__':
    main()
