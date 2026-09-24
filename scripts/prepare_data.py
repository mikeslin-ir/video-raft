"""Build the evidence pool and Video-RAFT train / test JSONL from one config.

Example:
    python scripts/prepare_data.py --config configs/lvbench.yaml
    python scripts/prepare_data.py --config configs/lvbench.yaml \
        --set build.negative_strategy=random out_dir=data/raft/lvbench_random
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from video_raft.data import (
    TimeSpan,
    attach_timed_text,
    load_lvbench,
    load_pool,
    parse_srt,
    save_pool,
    segment_video,
    video_split,
)
from video_raft.examples import BuildConfig, iter_eval_examples, iter_train_examples
from video_raft.retrieval import EmbeddingRetriever, PrecomputedRetriever


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides:
        key, val = ov.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def build_pool(cfg: dict, samples, durations) -> dict:
    captions = defaultdict(list)
    if cfg.get("captions"):
        for line in Path(cfg["captions"]).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                captions[r["video_id"]].append((TimeSpan(r["start"], r["end"]), r["text"]))
    pool = {}
    for vid in sorted({s.video_id for s in samples}):
        clips = segment_video(vid, durations.get(vid, 0.0), cfg.get("clip_len", 30.0))
        if not clips:
            continue
        attach_timed_text(clips, captions[vid], field="caption")
        srt = Path(cfg.get("subtitles_dir") or "/nonexistent") / f"{vid}.srt"
        if srt.exists():
            attach_timed_text(clips, parse_srt(srt.read_text(errors="ignore")), field="asr")
        pool[vid] = clips
    return pool


def make_retriever(r: dict):
    if r["type"] == "embedding":
        return EmbeddingRetriever.from_pretrained(r["model"], device=r.get("device"))
    if r["type"] == "precomputed":
        return PrecomputedRetriever(r["path"])
    raise ValueError(f"Unknown retriever type {r['type']!r}")


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w") as f:
        for ex in rows:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted.key=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    samples, durations = load_lvbench(cfg["lvbench_meta"])
    pool_path = Path(cfg["pool"])
    if not pool_path.exists():
        save_pool(build_pool(cfg, samples, durations), pool_path)
    pool = load_pool(pool_path)

    retriever = make_retriever(cfg["retriever"])
    build_cfg = BuildConfig(**cfg.get("build", {}))
    split = {s.uid: video_split(s.video_id, cfg["test_frac"], cfg["split_seed"]) for s in samples}

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    n_tr = write_jsonl(out / "train.jsonl", iter_train_examples(
        [s for s in samples if split[s.uid] == "train"], pool, retriever, build_cfg))
    n_te = write_jsonl(out / "test.jsonl", iter_eval_examples(
        [s for s in samples if split[s.uid] == "test"], pool, retriever, build_cfg))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"train: {n_tr} examples, test: {n_te} examples -> {out}")


if __name__ == "__main__":
    main()
