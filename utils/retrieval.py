"""Dataset normalization and normalized text embeddings shared by both retrievers."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any
OPTION_PATTERN = re.compile(r"\n\(([A-Z])\)\s*")
DEFAULT_RETRIEVAL_INSTRUCTION = (
    "Given a multiple-choice question about a video, retrieve the video clip captions "
    "that contain the evidence needed to answer it."
)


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


def load_cgbench_questions(args):
    """Normalize CG-Bench without exposing labels to the retrieval query."""
    if not 0 < args.test_ratio < 1:
        raise ValueError("--test-ratio must be between 0 and 1")
    records = json.loads((Path(args.data_dir) / "cgbench.json").read_text())
    samples, seen = [], set()
    for record in records:
        uid = str(record["qid"])
        if uid in seen:
            raise ValueError(f"Duplicate qid: {uid}")
        seen.add(uid)
        choices = record["choices"]
        if (not isinstance(choices, list) or not 2 <= len(choices) <= 26
                or any(not isinstance(x, str) or not x.strip() for x in choices)):
            raise ValueError(f"Invalid choices: {uid}")
        options = {chr(65 + i): text for i, text in enumerate(choices)}
        answer = record.get("right_answer")
        if answer is not None and answer not in options:
            raise ValueError(f"Invalid right_answer: {uid}")
        intervals = record.get("clue_intervals", [])
        if any(len(x) != 2 or not all(isinstance(t, (int, float)) and math.isfinite(t) for t in x)
               or x[0] < 0 or x[1] < x[0] for x in intervals):
            raise ValueError(f"Invalid clue intervals: {uid}")
        question = record["question"].strip()
        video_id = str(record["video_uid"])
        samples.append(dict(
            uid=uid, video_id=video_id, question=question, options=options,
            retrieval_query=question + "\n" + "\n".join(
                f"({label}) {text}" for label, text in options.items()),
            answer=answer, clue_intervals=intervals,
            question_type=[record["sub_category"]] if record.get("sub_category") else [],
            split=_video_split(video_id, args.seed, args.test_ratio)))
    return samples


def load_questions(args, *, write_output=True) -> list[dict[str, Any]]:
    """Load normalized QA records and split them by video."""
    if args.dataset == "cgbench":
        if not 0 < args.test_ratio < 1:
            raise ValueError("--test-ratio must be between 0 and 1")
        samples = load_cgbench_questions(args)
        if write_output:
            _write_jsonl_atomic(samples, _output_dir(args) / "questions.jsonl")
        return samples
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
    if write_output:
        _write_jsonl_atomic(samples, _output_dir(args) / "questions.jsonl")
    return samples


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
