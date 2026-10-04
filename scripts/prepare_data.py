"""Stage A + data construction: evidence pool, retrieval, hard negatives, train/test JSONL.

Proposal §5-§9. Example:
    python scripts/prepare_data.py --dataset lvbench --data-dir data/lvbench \
        --negatives temporal+retriever --out data/raft/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
# FFmpeg may place a final frame/audio packet just beyond an exact segment
# boundary into the preceding segment. Do not interpret sub-100 ms timestamp
# rounding as a new evidence clip.
SEGMENT_BOUNDARY_TOLERANCE_SEC = 0.1
OPTION_PATTERN = re.compile(r"\n\(([A-Z])\)\s*")
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_RETRIEVAL_INSTRUCTION = (
    "Given a multiple-choice question about a video, retrieve the video clip captions "
    "that contain the evidence needed to answer it."
)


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


def _output_dir(args) -> Path:
    return Path(args.out).expanduser().resolve() if args.out else Path(args.data_dir).resolve()


def _write_jsonl_atomic(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output_file:
            for record in records:
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_evidence_pool(args) -> dict[str, list[dict[str, Any]]]:
    """Load a previously materialized evidence_pool.jsonl without splitting videos."""
    path = Path(args.evidence_pool).expanduser().resolve() if args.evidence_pool else (
        Path(args.data_dir).expanduser().resolve() / "evidence_pool.jsonl"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Evidence-pool manifest not found: {path}")
    pool: dict[str, list[dict[str, Any]]] = {}
    seen = set()
    with path.open(encoding="utf-8") as manifest_file:
        for line_number, line in enumerate(manifest_file, 1):
            if not line.strip():
                continue
            try:
                clip = json.loads(line)
                clip_id, video_id = str(clip["clip_id"]), str(clip["video_id"])
                float(clip["start_time"]); float(clip["end_time"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid evidence record on line {line_number} of {path}") from exc
            if clip_id in seen:
                raise ValueError(f"Duplicate clip_id {clip_id!r} in {path}")
            seen.add(clip_id)
            pool.setdefault(video_id, []).append(clip)
    for clips in pool.values():
        clips.sort(key=lambda clip: (float(clip["start_time"]), int(clip["clip_index"])))
    return pool


def _timestamp_seconds(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "none", "null"}:
        return None
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"Unsupported timestamp: {value!r}")
    numbers = [float(part) for part in parts]
    return sum(number * 60 ** power for power, number in enumerate(reversed(numbers)))


def _parse_time_reference(
    reference: str,
) -> tuple[float | None, float | None, bool, bool, bool]:
    parts = reference.split("-", 1)
    if len(parts) != 2:
        raise ValueError(f"Unsupported time reference: {reference!r}")
    start, end = _timestamp_seconds(parts[0]), _timestamp_seconds(parts[1])
    repaired_missing = start is None or end is None
    if start is None and end is None:
        return None, None, False, True, True
    if start is None:
        start = end
    if end is None:
        end = start
    assert start is not None and end is not None
    reversed_interval = end < start
    if reversed_interval:
        start, end = end, start
    return start, end, reversed_interval, repaired_missing, False


def _parse_question(question: str) -> tuple[str, dict[str, str]]:
    parts = OPTION_PATTERN.split(question)
    stem = parts[0].strip()
    options = {
        parts[index]: parts[index + 1].strip()
        for index in range(1, len(parts) - 1, 2)
    }
    return stem, options


def _video_split(video_id: str, seed: int, test_ratio: float) -> str:
    digest = hashlib.sha256(f"{seed}:{video_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "test" if value < test_ratio else "train"


def load_questions(args) -> list[dict[str, Any]]:
    """Load normalized LVBench QA records and split them by video."""
    if args.dataset != "lvbench":
        raise NotImplementedError(f"Question loading is not implemented for {args.dataset!r}")
    if not 0 < args.test_ratio < 1:
        raise ValueError(f"--test-ratio must be between 0 and 1, got {args.test_ratio}")
    metadata_path = Path(args.data_dir).expanduser().resolve() / "video_info.meta.jsonl"
    samples = []
    seen_uids = set()
    with metadata_path.open(encoding="utf-8") as metadata_file:
        for line_number, line in enumerate(metadata_file, 1):
            if not line.strip():
                continue
            try:
                video = json.loads(line)
                video_id = str(video["key"])
                video_info = video["video_info"]
                qa_records = video["qa"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid LVBench metadata on line {line_number}") from exc
            split = _video_split(video_id, args.seed, args.test_ratio)
            for qa in qa_records:
                uid = str(qa["uid"])
                if uid in seen_uids:
                    raise ValueError(f"Duplicate LVBench question uid: {uid}")
                seen_uids.add(uid)
                raw_reference = str(qa["time_reference"])
                start, end, reversed_interval, repaired_missing, unavailable = (
                    _parse_time_reference(raw_reference)
                )
                question, options = _parse_question(str(qa["question"]))
                samples.append({
                    "uid": uid,
                    "video_id": video_id,
                    "video_type": video.get("type"),
                    "question": question,
                    "options": options,
                    "retrieval_query": str(qa["question"]).strip(),
                    "answer": str(qa["answer"]),
                    "question_type": list(qa.get("question_type", [])),
                    "time_reference": raw_reference,
                    "gold_start_time": round(start, 6) if start is not None else None,
                    "gold_end_time": round(end, 6) if end is not None else None,
                    "time_reference_reversed": reversed_interval,
                    "time_reference_missing_endpoint": repaired_missing,
                    "time_reference_unavailable": unavailable,
                    "video_info": video_info,
                    "split": split,
                })
    _write_jsonl_atomic(samples, _output_dir(args) / "questions.jsonl")
    return samples


def map_gold_evidence(samples, pool, args) -> None:
    """Attach at least one temporally grounded evidence clip to every QA sample."""
    if not 0 <= args.gold_iou_threshold <= 1:
        raise ValueError("--gold-iou-threshold must be between 0 and 1")
    mapped_samples = []
    for sample in samples:
        clips = pool.get(sample["video_id"])
        if not clips:
            raise KeyError(f"No evidence clips found for video {sample['video_id']!r}")
        gold_start, gold_end = sample["gold_start_time"], sample["gold_end_time"]
        if gold_start is None or gold_end is None:
            # A missing interval cannot support a truthful clip-level gold label.
            # Exclude it instead of silently introducing a false positive.
            continue
        point = math.isclose(gold_start, gold_end)
        gold = []
        best_evidence = None
        for clip in clips:
            clip_start, clip_end = float(clip["start_time"]), float(clip["end_time"])
            if point:
                overlaps = clip_start <= gold_start < clip_end
                if not overlaps and clip is clips[-1]:
                    overlaps = math.isclose(gold_start, clip_end)
                overlap, temporal_iou = (0.0, 1.0 if overlaps else 0.0)
            else:
                overlap = max(0.0, min(clip_end, gold_end) - max(clip_start, gold_start))
                union = max(clip_end, gold_end) - min(clip_start, gold_start)
                temporal_iou = overlap / union if union else 0.0
                overlaps = overlap > 0
            evidence = {
                "clip_id": clip["clip_id"],
                "overlap_seconds": round(overlap, 6),
                "temporal_iou": round(temporal_iou, 6),
            }
            if best_evidence is None or temporal_iou > best_evidence[0]:
                best_evidence = (temporal_iou, evidence)
            if overlaps and temporal_iou >= args.gold_iou_threshold:
                gold.append(evidence)
        if not gold:
            assert best_evidence is not None
            gold.append(best_evidence[1])

        sample["gold_evidence"] = gold
        sample["gold_clip_ids"] = [item["clip_id"] for item in gold]
        mapped_samples.append(sample)
    samples[:] = mapped_samples
    _write_jsonl_atomic(samples, _output_dir(args) / "questions.gold.jsonl")


def _caption_paths(args) -> list[Path]:
    if args.captions:
        return [Path(path).expanduser().resolve() for path in args.captions]
    data_dir = Path(args.data_dir).expanduser().resolve()
    shards = sorted(data_dir.glob("clip_captions.shard_*-of-*.jsonl"))
    return shards or [data_dir / "clip_captions.jsonl"]


def _load_captions(args) -> dict[str, str]:
    captions = {}
    for path in _caption_paths(args):
        if not path.is_file():
            raise FileNotFoundError(f"Caption file not found: {path}")
        with path.open(encoding="utf-8") as caption_file:
            for line_number, line in enumerate(caption_file, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if record.get("status") == "complete" and record.get("caption"):
                        captions[str(record["clip_id"])] = str(record["caption"]).strip()
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid caption on line {line_number} of {path}") from exc
    return captions


def _embedding_fingerprint(ids: list[str], texts: list[str], model_name: str) -> str:
    digest = hashlib.sha256(model_name.encode())
    for item_id, text in zip(ids, texts):
        digest.update(b"\0"); digest.update(item_id.encode()); digest.update(b"\0"); digest.update(text.encode())
    return digest.hexdigest()


def _load_embedding_cache(prefix: Path, fingerprint: str):
    import numpy as np
    matrix_path, metadata_path = prefix.with_suffix(".npy"), prefix.with_suffix(".json")
    if not matrix_path.is_file() or not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("fingerprint") != fingerprint:
        return None
    matrix = np.load(matrix_path)
    if matrix.shape[0] != metadata.get("count"):
        return None
    return matrix


def _load_clip_embeddings_for_semantic_negatives(args):
    """Load cached normalized clip embeddings and return their row lookup."""
    import numpy as np

    if args.clip_embeddings:
        prefix = Path(args.clip_embeddings).expanduser().resolve()
        if prefix.suffix in {".npy", ".json"}:
            prefix = prefix.with_suffix("")
    elif args.retrieved:
        prefix = (
            Path(args.retrieved).expanduser().resolve().parent / "embeddings" / "clips"
        )
    else:
        prefix = _output_dir(args) / "embeddings" / "clips"

    matrix_path = prefix.with_suffix(".npy")
    metadata_path = prefix.with_suffix(".json")
    if not matrix_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "Semantic negatives require cached clip embeddings. Expected "
            f"{matrix_path} and {metadata_path}; pass --clip-embeddings to select "
            "a different cache."
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        clip_ids = [str(clip_id) for clip_id in metadata["ids"]]
        expected_count = int(metadata["count"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid clip-embedding metadata: {metadata_path}") from exc
    matrix = np.load(matrix_path, mmap_mode="r")
    if matrix.ndim != 2 or matrix.shape[0] != expected_count:
        raise ValueError(
            f"Clip embedding shape {matrix.shape} does not match count "
            f"{expected_count} in {metadata_path}"
        )
    if len(clip_ids) != expected_count or len(set(clip_ids)) != len(clip_ids):
        raise ValueError(f"Invalid or duplicate clip IDs in {metadata_path}")
    return matrix, {clip_id: index for index, clip_id in enumerate(clip_ids)}


def _save_embedding_cache(prefix: Path, matrix, ids: list[str], fingerprint: str, model_name: str) -> None:
    import numpy as np
    prefix.parent.mkdir(parents=True, exist_ok=True)
    temporary_matrix = prefix.with_suffix(".npy.tmp")
    with temporary_matrix.open("wb") as output_file:
        np.save(output_file, matrix)
    temporary_matrix.replace(prefix.with_suffix(".npy"))
    metadata = {"model": model_name, "count": len(ids), "ids": ids, "fingerprint": fingerprint}
    temporary_metadata = prefix.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(prefix.with_suffix(".json"))


def _encode_texts(model, tokenizer, texts: list[str], args):
    import numpy as np
    import torch
    vectors = []
    for start in range(0, len(texts), args.embedding_batch_size):
        batch = tokenizer(
            texts[start:start + args.embedding_batch_size], padding=True, truncation=True,
            max_length=args.embedding_max_length, return_tensors="pt",
        ).to(args.embedding_device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            if tokenizer.padding_side == "left":
                pooled = hidden[:, -1]
            else:
                sequence_lengths = batch["attention_mask"].sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(hidden.shape[0], device=hidden.device), sequence_lengths
                ]
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.float().cpu().numpy())
    return np.concatenate(vectors, axis=0)


def _rank_with_cosine(clip_embeddings, question_embedding, indices, top_k: int):
    """Return (global clip index, cosine score) pairs using exact NumPy search."""
    scores = clip_embeddings[indices] @ question_embedding
    ranked_local = scores.argsort()[::-1][:top_k]
    return [(indices[local], float(scores[local])) for local in ranked_local]


def _build_faiss_indices(clip_embeddings, indices_by_video, args):
    """Build one cosine-compatible FAISS index for each video's evidence pool."""
    try:
        import faiss
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "FAISS retrieval requires faiss-cpu or faiss-gpu; install one of them "
            "or use --retrieval-backend cosine"
        ) from exc

    dimension = clip_embeddings.shape[1]
    indices = {}
    for video_id, global_indices in indices_by_video.items():
        if args.faiss_index == "flat":
            index = faiss.IndexFlatIP(dimension)
        else:
            index = faiss.IndexHNSWFlat(
                dimension, args.faiss_hnsw_m, faiss.METRIC_INNER_PRODUCT
            )
            index.hnsw.efConstruction = args.faiss_ef_construction
            index.hnsw.efSearch = args.faiss_ef_search
        vectors = np.ascontiguousarray(
            clip_embeddings[global_indices], dtype=np.float32
        )
        index.add(vectors)
        indices[video_id] = (index, global_indices)
    return indices


def _rank_with_faiss(faiss_indices, video_id, question_embedding, top_k: int):
    """Return (global clip index, cosine score) pairs from a video's FAISS index."""
    import numpy as np

    index, global_indices = faiss_indices[video_id]
    query = np.ascontiguousarray(question_embedding[None, :], dtype=np.float32)
    scores, local_indices = index.search(query, min(top_k, index.ntotal))
    return [
        (global_indices[local_index], float(score))
        for local_index, score in zip(local_indices[0], scores[0])
        if local_index >= 0
    ]


def retrieve(samples, pool, args):
    """Embed questions and caption prompts with Qwen3-Embedding-4B and retrieve per video."""
    if args.retriever != "embedding":
        raise NotImplementedError("MERIT retrieval is not implemented yet")
    captions = _load_captions(args)
    clips = [clip for video_clips in pool.values() for clip in video_clips]
    missing = [clip["clip_id"] for clip in clips if clip["clip_id"] not in captions]
    if missing and not args.allow_missing_captions:
        raise RuntimeError(
            f"Missing captions for {len(missing)} of {len(clips)} clips; finish captioning "
            "or pass --allow-missing-captions for a partial development run"
        )
    clip_ids = [clip["clip_id"] for clip in clips]
    clip_texts = [
        f"Video clip evidence.\nTimestamp: {clip['timestamp']}\nVisual caption: "
        f"{captions.get(clip['clip_id'], 'Caption unavailable.')}"
        for clip in clips
    ]
    question_ids = [sample["uid"] for sample in samples]
    question_texts = [
        f"Instruct: {args.retrieval_instruction}\nQuery: {sample['retrieval_query']}"
        for sample in samples
    ]
    _write_jsonl_atomic(
        [
            {"clip_id": clip["clip_id"], "video_id": clip["video_id"], "text": text}
            for clip, text in zip(clips, clip_texts)
        ],
        _output_dir(args) / "clip_embedding_inputs.jsonl",
    )
    _write_jsonl_atomic(
        [
            {"uid": sample["uid"], "video_id": sample["video_id"], "text": text}
            for sample, text in zip(samples, question_texts)
        ],
        _output_dir(args) / "question_embedding_inputs.jsonl",
    )
    cache_dir = _output_dir(args) / "embeddings"
    clip_fp = _embedding_fingerprint(clip_ids, clip_texts, args.embedding_model)
    question_fp = _embedding_fingerprint(question_ids, question_texts, args.embedding_model)
    clip_embeddings = _load_embedding_cache(cache_dir / "clips", clip_fp)
    question_embeddings = _load_embedding_cache(cache_dir / "questions", question_fp)
    if clip_embeddings is None or question_embeddings is None:
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Transformers is required for Qwen3-Embedding retrieval") from exc
        tokenizer = AutoTokenizer.from_pretrained(args.embedding_model, padding_side="left")
        model = AutoModel.from_pretrained(
            args.embedding_model, dtype="auto", attn_implementation="sdpa"
        ).to(args.embedding_device).eval()
        if clip_embeddings is None:
            clip_embeddings = _encode_texts(model, tokenizer, clip_texts, args)
            _save_embedding_cache(cache_dir / "clips", clip_embeddings, clip_ids, clip_fp, args.embedding_model)
        if question_embeddings is None:
            question_embeddings = _encode_texts(model, tokenizer, question_texts, args)
            _save_embedding_cache(
                cache_dir / "questions", question_embeddings, question_ids,
                question_fp, args.embedding_model,
            )
    indices_by_video: dict[str, list[int]] = {}
    for index, clip in enumerate(clips):
        indices_by_video.setdefault(clip["video_id"], []).append(index)
    faiss_indices = None
    if args.retrieval_backend == "faiss":
        faiss_indices = _build_faiss_indices(clip_embeddings, indices_by_video, args)
    retrieved = {}
    output_records = []
    for sample_index, sample in enumerate(samples):
        indices = indices_by_video[sample["video_id"]]
        if faiss_indices is None:
            ranked = _rank_with_cosine(
                clip_embeddings, question_embeddings[sample_index], indices, args.top_k
            )
        else:
            ranked = _rank_with_faiss(
                faiss_indices, sample["video_id"],
                question_embeddings[sample_index], args.top_k,
            )
        candidates = [
            {"rank": rank, "clip_id": clips[clip_index]["clip_id"], "score": score}
            for rank, (clip_index, score) in enumerate(ranked, 1)
        ]
        retrieved[sample["uid"]] = candidates
        output_records.append({"uid": sample["uid"], "video_id": sample["video_id"], "candidates": candidates})
    _write_jsonl_atomic(output_records, _output_dir(args) / "retrieved.jsonl")
    return retrieved


def sample_negatives(samples, pool, retrieved, args):
    """Sample negatives that fill fixed-size RAFT training evidence sets."""
    if args.num_evidence <= 0:
        raise ValueError(f"--num-evidence must be positive, got {args.num_evidence}")
    if args.example_mode not in {
        "random-negative", "retriever-aware", "temporal-negative",
        "semantic-negative",
    }:
        raise ValueError(
            f"Negative sampling is unsupported for mode {args.example_mode!r}"
        )

    semantic_embeddings = semantic_rows = None
    if args.example_mode == "semantic-negative":
        semantic_embeddings, semantic_rows = (
            _load_clip_embeddings_for_semantic_negatives(args)
        )

    negatives = {}
    for sample in samples:
        if sample["split"] != "train":
            continue

        gold_clip_ids = list(dict.fromkeys(map(str, sample["gold_clip_ids"])))
        if len(gold_clip_ids) > args.num_evidence:
            raise ValueError(
                f"Question {sample['uid']!r} has {len(gold_clip_ids)} gold clips, "
                f"which exceeds --num-evidence={args.num_evidence}"
            )

        gold_set = set(gold_clip_ids)
        count = args.num_evidence - len(gold_clip_ids)
        if args.example_mode == "random-negative":
            candidates = [
                {"clip_id": str(clip["clip_id"])}
                for clip in pool.get(sample["video_id"], [])
                if str(clip["clip_id"]) not in gold_set
            ]
            seed = hashlib.sha256(
                f"{args.seed}:{sample['uid']}:random-negatives".encode()
            ).digest()
            rng = random.Random(int.from_bytes(seed[:8], "big"))
            selected = rng.sample(candidates, count) if len(candidates) >= count else []
        elif args.example_mode == "retriever-aware":
            retrieved_candidates = retrieved.get(sample["uid"])
            if retrieved_candidates is None:
                raise KeyError(
                    f"No retrieved candidates for question {sample['uid']!r}"
                )
            candidates = []
            seen = set()
            for candidate in retrieved_candidates:
                clip_id = str(candidate["clip_id"])
                if clip_id in gold_set or clip_id in seen:
                    continue
                seen.add(clip_id)
                candidates.append(candidate)
            selected = candidates[:count]
        elif args.example_mode == "temporal-negative":
            video_clips = pool.get(sample["video_id"], [])
            clips_by_id = {
                str(clip["clip_id"]): clip for clip in video_clips
            }
            try:
                gold_clips = [clips_by_id[clip_id] for clip_id in gold_clip_ids]
            except KeyError as exc:
                raise KeyError(
                    f"Gold clip {exc.args[0]!r} for question {sample['uid']!r} "
                    "is missing from the evidence pool"
                ) from exc

            candidates = []
            for clip in video_clips:
                clip_id = str(clip["clip_id"])
                if clip_id in gold_set:
                    continue
                clip_start, clip_end = (
                    float(clip["start_time"]), float(clip["end_time"])
                )
                clip_center = (clip_start + clip_end) / 2
                distances = []
                for gold_clip in gold_clips:
                    gold_start, gold_end = (
                        float(gold_clip["start_time"]),
                        float(gold_clip["end_time"]),
                    )
                    center_distance = abs(
                        clip_center - (gold_start + gold_end) / 2
                    )
                    distances.append(
                        (center_distance, str(gold_clip["clip_id"]))
                    )
                temporal_distance, matched_gold_clip_id = min(distances)
                candidates.append({
                    "clip_id": clip_id,
                    "negative_type": "temporal",
                    "temporal_distance_seconds": temporal_distance,
                    "matched_gold_clip_id": matched_gold_clip_id,
                    "_clip_index": int(clip["clip_index"]),
                })
            candidates.sort(key=lambda candidate: (
                candidate["temporal_distance_seconds"], candidate["_clip_index"],
                candidate["clip_id"],
            ))
            selected = candidates[:count]
        else:
            import numpy as np

            assert semantic_embeddings is not None and semantic_rows is not None
            video_clips = pool.get(sample["video_id"], [])
            missing_gold = [
                clip_id for clip_id in gold_clip_ids if clip_id not in semantic_rows
            ]
            if missing_gold:
                raise KeyError(
                    f"Gold clips for question {sample['uid']!r} are missing from the "
                    f"embedding cache: {missing_gold}"
                )
            candidate_clips = [
                clip for clip in video_clips
                if str(clip["clip_id"]) not in gold_set
            ]
            missing_candidates = [
                str(clip["clip_id"]) for clip in candidate_clips
                if str(clip["clip_id"]) not in semantic_rows
            ]
            if missing_candidates:
                raise KeyError(
                    f"{len(missing_candidates)} candidate clips for question "
                    f"{sample['uid']!r} are missing from the embedding cache"
                )

            gold_matrix = semantic_embeddings[
                [semantic_rows[clip_id] for clip_id in gold_clip_ids]
            ]
            candidate_matrix = semantic_embeddings[
                [semantic_rows[str(clip["clip_id"])] for clip in candidate_clips]
            ]
            similarities = candidate_matrix @ gold_matrix.T
            matched_gold_indices = np.argmax(similarities, axis=1)
            candidates = []
            for clip, scores, matched_index in zip(
                candidate_clips, similarities, matched_gold_indices
            ):
                candidates.append({
                    "clip_id": str(clip["clip_id"]),
                    "negative_type": "semantic",
                    "semantic_similarity": float(scores[matched_index]),
                    "matched_gold_clip_id": gold_clip_ids[int(matched_index)],
                    "_clip_index": int(clip["clip_index"]),
                })
            candidates.sort(key=lambda candidate: (
                -candidate["semantic_similarity"], candidate["_clip_index"],
                candidate["clip_id"],
            ))
            selected = candidates[:count]

        if len(candidates) < count:
            raise ValueError(
                f"Question {sample['uid']!r} needs {count} {args.example_mode} "
                "negatives to reach "
                f"{args.num_evidence} evidence clips, but only {len(candidates)} "
                "eligible candidates are available"
            )
        negatives[sample["uid"]] = selected
    return negatives


def _load_retrieved(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load and validate a previously generated retrieved.jsonl."""
    retrieved = {}
    with path.open(encoding="utf-8") as retrieval_file:
        for line_number, line in enumerate(retrieval_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                uid = str(record["uid"])
                candidates = record["candidates"]
                if not isinstance(candidates, list):
                    raise TypeError("candidates must be a list")
                for candidate in candidates:
                    str(candidate["clip_id"])
                    int(candidate["rank"])
                    float(candidate["score"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid retrieval record on line {line_number} of {path}"
                ) from exc
            if uid in retrieved:
                raise ValueError(f"Duplicate retrieval uid {uid!r} in {path}")
            retrieved[uid] = candidates
    return retrieved


def write_examples(samples, pool, retrieved, negatives, args):
    """Write answer-only SFT or negative-augmented RAFT examples."""
    if args.example_mode not in {
        "answer-only", "random-negative", "retriever-aware", "temporal-negative",
        "semantic-negative",
    }:
        raise NotImplementedError(f"Unsupported example mode: {args.example_mode!r}")
    answer_only = args.example_mode == "answer-only"
    if retrieved is None:
        raise ValueError(f"{args.example_mode} examples require retrieved candidates")
    if not answer_only and negatives is None:
        raise ValueError(f"{args.example_mode} examples require sampled negatives")

    captions = _load_captions(args)
    clips_by_id = {
        str(clip["clip_id"]): clip
        for video_clips in pool.values()
        for clip in video_clips
    }
    system_prompt = (
        "Answer the multiple-choice video question using the candidate evidence. "
        + ("Output only `Answer: <option>`." if answer_only else
           "Identify the relevant evidence and output the answer option.")
    )
    outputs = {"all": [], "train": [], "test": []}
    for sample in samples:
        evidence = []
        evidence_blocks = []
        if answer_only or sample["split"] == "test":
            candidates = retrieved.get(sample["uid"])
            if candidates is None:
                raise KeyError(f"No retrieved candidates for question {sample['uid']!r}")
            if not answer_only and len(candidates) < args.num_evidence:
                raise ValueError(
                    f"Question {sample['uid']!r} has only {len(candidates)} retrieved "
                    f"candidates; {args.example_mode} test examples require "
                    f"{args.num_evidence}"
                )
            if not answer_only:
                candidates = candidates[:args.num_evidence]
            candidate_items = [
                (str(candidate["clip_id"]), candidate) for candidate in candidates
            ]
        else:
            negative_candidates = negatives.get(sample["uid"])
            if negative_candidates is None:
                raise KeyError(f"No negatives for question {sample['uid']!r}")
            candidate_items = [
                (clip_id, None) for clip_id in sample["gold_clip_ids"]
            ]
            candidate_items = list(dict.fromkeys(candidate_items))
            candidate_items += [
                (str(candidate["clip_id"]), candidate)
                for candidate in negative_candidates
            ]
            if len(candidate_items) != args.num_evidence:
                raise AssertionError(
                    f"Question {sample['uid']!r} has {len(candidate_items)} evidence "
                    f"items instead of {args.num_evidence}"
                )
        shuffle_seed = hashlib.sha256(
            f"{args.seed}:{sample['uid']}:evidence-order".encode()
        ).digest()
        random.Random(int.from_bytes(shuffle_seed[:8], "big")).shuffle(candidate_items)
        gold_clip_ids = set(sample["gold_clip_ids"])
        for evidence_number, (clip_id, candidate) in enumerate(candidate_items, 1):
            clip = clips_by_id.get(clip_id)
            if clip is None:
                raise KeyError(f"Evidence clip {clip_id!r} is missing from the evidence pool")
            caption = captions.get(clip_id)
            if not caption:
                raise KeyError(f"Evidence clip {clip_id!r} has no completed caption")
            evidence_id = f"E{evidence_number}"
            timestamp = str(clip["timestamp"])
            evidence_record = {
                "evidence_id": evidence_id,
                "clip_id": clip_id,
                "video_id": clip["video_id"],
                "start_time": clip["start_time"],
                "end_time": clip["end_time"],
                "timestamp": timestamp,
                "caption": caption,
                "is_gold": clip_id in gold_clip_ids,
            }
            if candidate is not None:
                if "rank" in candidate and "score" in candidate:
                    evidence_record["retrieval_rank"] = int(candidate["rank"])
                    evidence_record["retrieval_score"] = float(candidate["score"])
                if "temporal_distance_seconds" in candidate:
                    evidence_record["negative_type"] = "temporal"
                    evidence_record["temporal_distance_seconds"] = float(
                        candidate["temporal_distance_seconds"]
                    )
                    evidence_record["matched_gold_clip_id"] = str(
                        candidate["matched_gold_clip_id"]
                    )
                if "semantic_similarity" in candidate:
                    evidence_record["negative_type"] = "semantic"
                    evidence_record["semantic_similarity"] = float(
                        candidate["semantic_similarity"]
                    )
                    evidence_record["matched_gold_clip_id"] = str(
                        candidate["matched_gold_clip_id"]
                    )
            evidence.append(evidence_record)
            evidence_blocks.append(f"[{evidence_id} | {timestamp}]\n{caption}")
        if not evidence:
            raise ValueError(f"Question {sample['uid']!r} has no candidate evidence")

        options_text = "\n".join(
            f"{label}. {text}" for label, text in sample["options"].items()
        )
        prompt = (
            f"Question:\n{sample['question']}\n\n"
            "Candidate Evidence:\n\n"
            + "\n\n".join(evidence_blocks)
            + f"\n\nOptions:\n{options_text}"
        )
        if answer_only:
            target = f"Answer: {sample['answer']}"
        else:
            relevant_evidence = ", ".join(
                item["evidence_id"] for item in evidence if item["is_gold"]
            )
            target = f"Relevant Evidence: {relevant_evidence}\nAnswer: {sample['answer']}"
        record = {
            "uid": sample["uid"],
            "video_id": sample["video_id"],
            "split": sample["split"],
            "question": sample["question"],
            "options": sample["options"],
            "answer": sample["answer"],
            "gold_clip_ids": list(sample["gold_clip_ids"]),
            "evidence": evidence,
            "prompt": prompt,
            "target": target,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target},
            ],
        }
        split = sample["split"]
        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split {split!r} for question {sample['uid']!r}")
        outputs["all"].append(record)
        outputs[split].append(record)

    output_dir = _output_dir(args)
    for split, records in outputs.items():
        _write_jsonl_atomic(records, output_dir / f"{split}.jsonl")
    return outputs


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
    ap.add_argument("--skip-build-evidence-pool", action="store_true",
                    help="load an existing evidence_pool.jsonl instead of splitting videos")
    ap.add_argument("--evidence-pool",
                    help="existing evidence manifest (defaults to DATA_DIR/evidence_pool.jsonl)")
    ap.add_argument("--stop-after",
                    choices=["evidence-pool", "questions", "gold", "retrieval", "all"],
                    default="all")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--gold-iou-threshold", type=float, default=0.3,
                    help="minimum temporal IoU for gold clips; falls back to the best clip")
    ap.add_argument("--retriever", default="embedding", choices=["embedding", "merit"])
    ap.add_argument("--retrieval-backend", default="cosine", choices=["cosine", "faiss"],
                    help="vector-search backend; cosine is exact NumPy search")
    ap.add_argument("--faiss-index", default="flat", choices=["flat", "hnsw"],
                    help="FAISS flat is exact; HNSW is approximate nearest-neighbor search")
    ap.add_argument("--faiss-hnsw-m", type=int, default=32,
                    help="number of HNSW graph neighbors per node")
    ap.add_argument("--faiss-ef-construction", type=int, default=200)
    ap.add_argument("--faiss-ef-search", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--retrieved",
                    help="reuse an existing retrieved.jsonl instead of running retrieval")
    ap.add_argument("--clip-embeddings",
                    help="clip embedding cache prefix or .npy path for semantic negatives; "
                         "defaults beside --retrieved")
    ap.add_argument("--captions", nargs="+",
                    help="caption JSONL file(s); defaults to shard files")
    ap.add_argument("--allow-missing-captions", action="store_true")
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument("--embedding-device", default="cuda:0")
    ap.add_argument("--embedding-batch-size", type=int, default=8)
    ap.add_argument("--embedding-max-length", type=int, default=8192)
    ap.add_argument("--retrieval-instruction", default=DEFAULT_RETRIEVAL_INSTRUCTION)
    ap.add_argument("--example-mode", default="answer-only",
                    choices=["answer-only", "random-negative", "retriever-aware",
                             "temporal-negative", "semantic-negative"],
                    help="answer-only supervises the answer over retrieved evidence; "
                         "RAFT modes train evidence selection using gold plus random, "
                         "retriever-ranked, temporally close, or semantically similar "
                         "negative evidence")
    ap.add_argument("--num-evidence", type=int, default=8,
                    help="fixed evidence count for negative-augmented RAFT examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output directory (defaults to --data-dir)")
    args = ap.parse_args()

    pool = load_evidence_pool(args) if args.skip_build_evidence_pool else build_evidence_pool(args)
    if args.evidence_pool_only or args.stop_after == "evidence-pool":
        return
    samples = load_questions(args)
    if args.stop_after == "questions":
        return
    map_gold_evidence(samples, pool, args)
    if args.stop_after == "gold":
        return
    if args.retrieved:
        retrieved = _load_retrieved(Path(args.retrieved).expanduser().resolve())
    else:
        retrieved = retrieve(samples, pool, args)
    if args.stop_after == "retrieval":
        return
    if args.example_mode == "answer-only":
        write_examples(samples, pool, retrieved, negatives=None, args=args)
        return
    negatives = sample_negatives(samples, pool, retrieved, args)
    write_examples(samples, pool, retrieved, negatives, args)


if __name__ == "__main__":
    main()
