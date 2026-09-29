"""Stage A + data construction: evidence pool, retrieval, hard negatives, train/test JSONL.

Proposal §5-§9. Example:
    python scripts/prepare_data.py --dataset lvbench --data-dir data/lvbench \
        --negatives temporal+retriever --out data/raft/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
# FFmpeg may place a final frame/audio packet just beyond an exact segment
# boundary into the preceding segment. Do not interpret sub-100 ms timestamp
# rounding as a new evidence clip.
SEGMENT_BOUNDARY_TOLERANCE_SEC = 0.1


def _format_timestamp(seconds: float) -> str:
    """Format seconds as an unambiguous HH:MM:SS.mmm timestamp."""
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _find_video(video_dir: Path, video_id: str) -> Path:
    """Resolve an LVBench video ID without assuming a single container format."""
    matches = [video_dir / f"{video_id}{extension}" for extension in VIDEO_EXTENSIONS]
    matches = [path for path in matches if path.is_file()]
    if not matches:
        raise FileNotFoundError(f"No video found for {video_id!r} in {video_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple videos found for {video_id!r}: {matches}")
    return matches[0]


def _probe_duration(source: Path) -> float:
    """Return primary-video duration, falling back to container duration."""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=duration:format=duration", "-of", "json", str(source),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        probe = json.loads(result.stdout)
        stream_duration = (probe.get("streams") or [{}])[0].get("duration")
        container_duration = probe.get("format", {}).get("duration")
        duration = float(stream_duration or container_duration)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is required to inspect source videos") from exc
    except (subprocess.CalledProcessError, json.JSONDecodeError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Could not determine video duration of {source}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Invalid video duration for {source}: {duration}")
    return duration


def _materialize_video_clips(
    source: Path, clip_dir: Path, clip_len: float, overwrite: bool
) -> tuple[list[Path], float]:
    """Re-encode one source into accurately bounded, independently playable clips."""
    duration = _probe_duration(source)
    marker_path = clip_dir / ".complete.json"
    source_stat = source.stat()
    expected_marker = {
        "source_video": str(source),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "clip_len": clip_len,
        "video_codec": "libx264",
        "video_crf": 23,
        "audio_codec": "aac",
    }
    existing_clips = sorted(clip_dir.glob("clip_*.mp4"))
    expected_count = max(
        1, math.ceil((duration - SEGMENT_BOUNDARY_TOLERANCE_SEC) / clip_len)
    )
    marker = {}
    if not overwrite and marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            marker = {}
        if all(marker.get(key) == value for key, value in expected_marker.items()):
            if marker.get("clip_count") == len(existing_clips) and existing_clips:
                if marker.get("duration") != duration or marker.get("duration_basis") != "video_stream":
                    marker.update(duration=duration, duration_basis="video_stream")
                    temporary_marker = marker_path.with_suffix(".tmp")
                    temporary_marker.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
                    temporary_marker.replace(marker_path)
                return existing_clips, duration

    expected_names = [f"clip_{index:05d}.mp4" for index in range(expected_count)]
    can_recover = (
        not overwrite
        and len(existing_clips) == expected_count
        and [clip.name for clip in existing_clips] == expected_names
        and all(clip.stat().st_size > 0 for clip in existing_clips)
    )
    if can_recover:
        try:
            _probe_duration(existing_clips[-1])
        except RuntimeError:
            can_recover = False
    if can_recover:
        marker = {
            **expected_marker, "duration": duration, "duration_basis": "video_stream",
            "clip_count": len(existing_clips),
        }
        clip_dir.mkdir(parents=True, exist_ok=True)
        temporary_marker = marker_path.with_suffix(".tmp")
        temporary_marker.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        temporary_marker.replace(marker_path)
        return existing_clips, duration

    clip_dir.mkdir(parents=True, exist_ok=True)
    for clip_path in existing_clips:
        clip_path.unlink()
    marker_path.unlink(missing_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "23", "-force_key_frames", f"expr:gte(t,n_forced*{clip_len})",
        "-c:a", "aac", "-f", "segment", "-segment_time", str(clip_len),
        "-reset_timestamps", "1", "-segment_start_number", "0",
        str(clip_dir / "clip_%05d.mp4"),
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required to create video clips") from exc
    except subprocess.CalledProcessError as exc:
        for clip_path in clip_dir.glob("clip_*.mp4"):
            clip_path.unlink()
        raise RuntimeError(f"ffmpeg failed while splitting {source}") from exc

    clips = sorted(clip_dir.glob("clip_*.mp4"))
    if not clips:
        raise RuntimeError(f"ffmpeg produced no clips for {source}")
    if len(clips) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} clips for {source}, but ffmpeg produced {len(clips)}"
        )
    marker = {
        **expected_marker, "duration": duration, "duration_basis": "video_stream",
        "clip_count": len(clips),
    }
    temporary_marker = marker_path.with_suffix(".tmp")
    temporary_marker.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    temporary_marker.replace(marker_path)
    return clips, duration


def build_evidence_pool(args) -> dict[str, list[dict[str, Any]]]:
    """Materialize fixed-length LVBench clips and write their evidence manifest."""
    if args.dataset != "lvbench":
        raise NotImplementedError(f"Evidence-pool construction is not implemented for {args.dataset!r}")
    if not math.isfinite(args.clip_len) or args.clip_len <= 0:
        raise ValueError(f"--clip-len must be positive and finite, got {args.clip_len}")
    if args.workers <= 0:
        raise ValueError(f"--workers must be positive, got {args.workers}")

    data_dir = Path(args.data_dir).expanduser().resolve()
    metadata_path, video_dir = data_dir / "video_info.meta.jsonl", data_dir / "all_videos"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"LVBench metadata not found: {metadata_path}")
    if not video_dir.is_dir():
        raise FileNotFoundError(f"LVBench video directory not found: {video_dir}")
    output_dir = Path(args.out).expanduser().resolve() if args.out else data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    clips_root = output_dir / "clips"

    videos = []
    seen = set()
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        for line_number, line in enumerate(metadata_file, start=1):
            if not line.strip():
                continue
            try:
                metadata = json.loads(line)
                video_id = str(metadata["key"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid metadata on line {line_number} of {metadata_path}") from exc
            if video_id in seen:
                raise ValueError(f"Duplicate video ID in metadata: {video_id!r}")
            seen.add(video_id)
            videos.append((video_id, _find_video(video_dir, video_id)))

    def split_video(video):
        video_id, source = video
        print(f"Splitting {video_id} into {args.clip_len:g}-second clips...", flush=True)
        return _materialize_video_clips(
            source, clips_root / video_id, args.clip_len, args.overwrite_clips
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        materialized = list(executor.map(split_video, videos))

    pool: dict[str, list[dict[str, Any]]] = {}
    manifest_path = output_dir / "evidence_pool.jsonl"
    temporary_manifest = manifest_path.with_suffix(".jsonl.tmp")
    try:
        with temporary_manifest.open("w", encoding="utf-8") as manifest_file:
            for (video_id, source_video), (clips, duration) in zip(videos, materialized):
                video_clips = []
                for clip_index, clip_path in enumerate(clips):
                    start_time = clip_index * args.clip_len
                    end_time = min(start_time + args.clip_len, duration)
                    clip = {
                        "clip_id": f"{video_id}_clip_{clip_index:05d}",
                        "video_id": video_id,
                        "clip_index": clip_index,
                        "clip_path": str(clip_path),
                        "source_video": str(source_video),
                        "start_time": round(start_time, 6),
                        "end_time": round(end_time, 6),
                        "duration": round(end_time - start_time, 6),
                        "timestamp": f"{_format_timestamp(start_time)}-{_format_timestamp(end_time)}",
                        "caption": None,
                    }
                    video_clips.append(clip)
                    manifest_file.write(json.dumps(clip, ensure_ascii=False) + "\n")
                pool[video_id] = video_clips
        temporary_manifest.replace(manifest_path)
    except BaseException:
        temporary_manifest.unlink(missing_ok=True)
        raise
    return pool


def load_questions(args):
    """§11: load QA samples with gold temporal evidence; split train/test by video."""
    raise NotImplementedError


def map_gold_evidence(samples, pool, args):
    """§7: mark clips overlapping the annotated supporting interval as gold."""
    raise NotImplementedError


def retrieve(samples, pool, args):
    """§6: Top-K candidates per question (simple embedding retriever or MERIT)."""
    raise NotImplementedError


def sample_negatives(samples, pool, retrieved, args):
    """§8: random / temporal / semantic / retriever-aware hard negatives."""
    raise NotImplementedError


def write_examples(samples, pool, retrieved, negatives, args):
    """§9: train = gold + negatives (shuffled); test = retriever Top-K (same for all models)."""
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lvbench", choices=["lvbench", "egolifeqa", "videomme"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--clip-len", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite-clips", action="store_true",
                    help="regenerate clips even when a completed set exists")
    ap.add_argument("--evidence-pool-only", action="store_true",
                    help="stop after building the evidence pool")
    ap.add_argument("--retriever", default="embedding", choices=["embedding", "merit"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--negatives", default="temporal+retriever",
                    help="random | temporal | semantic | retriever, or a '+' mixture")
    ap.add_argument("--num-candidates", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output directory (defaults to --data-dir)")
    args = ap.parse_args()

    pool = build_evidence_pool(args)
    if args.evidence_pool_only:
        return
    samples = load_questions(args)
    map_gold_evidence(samples, pool, args)
    retrieved = retrieve(samples, pool, args)
    negatives = sample_negatives(samples, pool, retrieved, args)
    write_examples(samples, pool, retrieved, negatives, args)


if __name__ == "__main__":
    main()
