"""Generate resumable dense visual captions for completed clips with Qwen3-VL."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = (
    "You are an expert video captioner.\n"
    "You will receive a short video segment represented by ordered frames and optional "
    "transcript lines with timestamps.\n"
    "Write a caption describing both the visual content and the audible content of the "
    "segment.\n"
    "Guidelines:\n\n"
    "- Describe visible actions, people, objects, and environment.\n"
    "- Include relevant speech, sounds, or audio events.\n"
    "- Keep the caption factual and neutral.\n"
    "- Do not mention frames, timestamps, or that the input came from frames.\n"
    "- Avoid speculation about emotions or intentions unless clearly visible or stated "
    "in speech.\n"
    "Output only the final caption text."
)


def ensure_conda_runtime() -> None:
    """Restart once with this environment's shared libraries visible to TorchCodec."""
    environment_lib = str(Path(sys.prefix) / "lib")
    library_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if environment_lib in library_paths or os.environ.get("VIDEO_RAFT_RUNTIME_READY"):
        return
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = ":".join(
        [environment_lib, *filter(None, library_paths)]
    )
    environment["VIDEO_RAFT_RUNTIME_READY"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def load_evidence_pool(manifest_path: Path) -> list[dict[str, Any]]:
    """Load and validate the canonical evidence-pool manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Evidence-pool manifest not found: {manifest_path}")
    records = []
    seen = set()
    required = {"clip_id", "video_id", "clip_index", "clip_path", "start_time", "end_time"}
    with manifest_path.open(encoding="utf-8") as manifest_file:
        for line_number, line in enumerate(manifest_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {line_number} of {manifest_path}") from exc
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number} of {manifest_path} is missing: {sorted(missing)}"
                )
            clip_id = str(record["clip_id"])
            if clip_id in seen:
                raise ValueError(f"Duplicate clip_id {clip_id!r} in {manifest_path}")
            seen.add(clip_id)
            clip_path = Path(record["clip_path"])
            if not clip_path.is_file():
                raise FileNotFoundError(
                    f"Clip for {clip_id!r} does not exist: {clip_path}"
                )
            records.append(record)
    if not records:
        raise ValueError(f"Evidence-pool manifest is empty: {manifest_path}")
    return records


def discover_clips(clips_dir: Path) -> list[dict[str, Any]]:
    """Discover clips only from video directories marked complete."""
    records = []
    for marker_path in sorted(clips_dir.glob("*/.complete.json")):
        video_dir = marker_path.parent
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        clips = sorted(video_dir.glob("clip_*.mp4"))
        if len(clips) != int(marker["clip_count"]):
            raise RuntimeError(
                f"Incomplete {video_dir}: expected {marker['clip_count']} clips, found {len(clips)}"
            )
        clip_len, duration = float(marker["clip_len"]), float(marker["duration"])
        for index, clip_path in enumerate(clips):
            start = index * clip_len
            records.append({
                "clip_id": f"{video_dir.name}_clip_{index:05d}",
                "video_id": video_dir.name,
                "clip_index": index,
                "clip_path": str(clip_path.resolve()),
                "start_time": round(start, 6),
                "end_time": round(min(start + clip_len, duration), 6),
            })
    return records


def belongs_to_shard(clip_id: str, shard_index: int, num_shards: int) -> bool:
    """Assign a clip to a stable shard independently of discovery order."""
    digest = hashlib.sha256(clip_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_shards == shard_index


def load_completed(output_path: Path, model_name: str, fps: float, prompt: str) -> set[str]:
    completed = set()
    if not output_path.exists():
        return completed
    with output_path.open(encoding="utf-8") as output_file:
        for line_number, line in enumerate(output_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if (
                    record.get("status") == "complete"
                    and record.get("model") == model_name
                    and record.get("sampling_fps") == fps
                    and record.get("prompt") == prompt
                ):
                    completed.add(str(record["clip_id"]))
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Malformed line {line_number} in {output_path}") from exc
    return completed


def load_model(model_name: str, attention: str | None):
    try:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "Missing Qwen3-VL dependencies. Install PyTorch, Accelerate, a recent "
            "Transformers release with Qwen3-VL, and video decoding support."
        ) from exc
    kwargs: dict[str, Any] = {"device_map": "auto", "dtype": "auto"}
    if attention:
        kwargs["attn_implementation"] = attention
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    return model, processor


def caption_batch(model, processor, records, prompt, fps, max_tokens):
    conversations = [[{
        "role": "user",
        "content": [
            {"type": "video", "video": record["clip_path"], "fps": fps},
            {"type": "text", "text": prompt},
        ],
    }] for record in records]
    inputs = processor.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
        processor_kwargs={
            "text_kwargs": {"padding": True},
            "videos_kwargs": {"cap_pixels_per_frame": True},
        },
    ).to(model.device)
    generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    trimmed = [result[len(source):] for source, result in zip(inputs.input_ids, generated)]
    return [text.strip() for text in processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", help="defaults to DATA_DIR/evidence_pool.jsonl")
    parser.add_argument("--clips-dir", help="clip-marker fallback directory")
    parser.add_argument("--discover-from-clips", action="store_true",
                        help="ignore the manifest and discover completed clip directories")
    parser.add_argument("--output", help="defaults to DATA_DIR/clip_captions.jsonl")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--dry-run", action="store_true",
                        help="discover pending clips without loading the model")
    parser.add_argument("--attn-implementation", choices=["sdpa", "flash_attention_2"])
    args = parser.parse_args()
    if min(args.fps, args.batch_size, args.max_new_tokens) <= 0:
        parser.error("--fps, --batch-size, and --max-new-tokens must be positive")
    if args.max_clips is not None and args.max_clips <= 0:
        parser.error("--max-clips must be positive")
    if args.num_shards <= 0:
        parser.error("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must satisfy 0 <= index < num-shards")

    data_dir = Path(args.data_dir).expanduser().resolve()
    clips_dir = Path(args.clips_dir).expanduser().resolve() if args.clips_dir else data_dir / "clips"
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else data_dir / "evidence_pool.jsonl"
    if args.output:
        output = Path(args.output).expanduser().resolve()
    elif args.num_shards == 1:
        output = data_dir / "clip_captions.jsonl"
    else:
        output = data_dir / (
            f"clip_captions.shard_{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl"
        )
    discovered = (
        discover_clips(clips_dir)
        if args.discover_from_clips
        else load_evidence_pool(manifest)
    )
    records = [
        record for record in discovered
        if belongs_to_shard(record["clip_id"], args.shard_index, args.num_shards)
    ]
    completed = load_completed(output, args.model, args.fps, args.prompt)
    pending = [record for record in records if record["clip_id"] not in completed]
    if args.max_clips is not None:
        pending = pending[:args.max_clips]
    print(
        f"Discovered {len(discovered)} clips; shard {args.shard_index}/{args.num_shards} "
        f"owns {len(records)}; {len(completed)} complete; {len(pending)} pending."
    )
    if args.dry_run or not pending:
        return

    ensure_conda_runtime()
    model, processor = load_model(args.model, args.attn_implementation)
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        captions = caption_batch(
            model, processor, batch, args.prompt, args.fps, args.max_new_tokens
        )
        append_results(output, batch, captions, args.model, args.fps, args.prompt)
        print(f"Captioned through {batch[-1]['clip_id']}", flush=True)


if __name__ == "__main__":
    main()
