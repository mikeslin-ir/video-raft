"""Build Video-RAFT train / eval JSONL from a config.

Example:
    python scripts/build_raft_data.py --config configs/lvbench_prototype.yaml
    python scripts/build_raft_data.py --config configs/lvbench_prototype.yaml \
        --override negative_strategy=random out_dir=data/raft/lvbench_random
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from video_raft.build import BuildConfig, iter_eval_examples, iter_train_examples, video_split
from video_raft.data import load_lvbench
from video_raft.evidence_pool import load_pool
from video_raft.retrieval import EmbeddingRetriever, PrecomputedRetriever


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides:
        key, val = ov.split("=", 1)
        cfg[key] = yaml.safe_load(val)
    return cfg


def make_retriever(cfg: dict):
    r = cfg["retriever"]
    if r["type"] == "embedding":
        return EmbeddingRetriever.from_pretrained(r["model"], device=r.get("device"))
    if r["type"] == "precomputed":
        return PrecomputedRetriever(r["path"])
    raise ValueError(f"Unknown retriever type {r['type']!r}")


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for ex in rows:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=value (YAML-parsed)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    samples, _ = load_lvbench(cfg["lvbench_meta"])
    pool = load_pool(cfg["pool"])
    retriever = make_retriever(cfg)
    build_cfg = BuildConfig(**cfg.get("build", {}))
    for k in ("negative_strategy", "answer_only", "num_candidates", "gold_absent_prob"):
        if k in cfg:
            setattr(build_cfg, k, cfg[k])

    split_seed, test_frac = cfg.get("split_seed", 0), cfg.get("test_frac", 0.3)
    train = [s for s in samples if video_split(s.video_id, test_frac, split_seed) == "train"]
    test = [s for s in samples if video_split(s.video_id, test_frac, split_seed) == "test"]

    out = Path(cfg["out_dir"])
    n_tr = write_jsonl(out / "train.jsonl", iter_train_examples(train, pool, retriever, build_cfg))
    n_te = write_jsonl(out / "test.jsonl", iter_eval_examples(test, pool, retriever, build_cfg))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"train: {n_tr} examples, test: {n_te} examples -> {out}")


if __name__ == "__main__":
    main()
