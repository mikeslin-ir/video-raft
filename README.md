# Video-RAFT

Retrieval-augmented fine-tuning with temporal and retriever-aware hard negatives for long-video QA.

> Train long-video QA models on gold evidence mixed with temporal and retriever-induced hard
> negatives so they learn to select trustworthy evidence and stay robust to noisy retrieval.

The full proposal is in [`docs/proposal.md`](docs/proposal.md). Video-RAFT is complementary to
MERIT: MERIT improves *retrieval*; Video-RAFT improves the downstream model's robustness *after*
retrieval, given the same Top-K candidates.

**This repo is a scaffold.** Interfaces, data classes and glue scripts are provided; the research
components are stubs marked `TODO(student, Week N)`, and the tests are the acceptance spec.
Start with [`docs/TASKS.md`](docs/TASKS.md). Files marked `*` contain student tasks.

## Layout

```text
src/video_raft/
  schema.py           Clip / QASample / TimeSpan
  segmentation.py   * timestamps, fixed-length segmentation, temporal IoU, gold mapping
  evidence_pool.py  * evidence-pool JSONL I/O, subtitle / caption attachment
  data/lvbench.py   * LVBench loader
  data/egolife.py   * EgoLifeQA loader
  data/videomme.py  * Video-MME Long loader (eval only)
  retrieval.py      * retriever interface, embedding retriever, precomputed (MERIT) retriever
  negatives.py      * random / temporal / semantic / retriever-aware / combined hard negatives
  prompt.py         * training prompt + target, output parser
  build.py          * train examples (gold + negatives), eval examples (retriever Top-K)
  metrics.py        * QA accuracy, evidence P/R/F1, Recall@K
scripts/
  caption_clips.py         * timed captions for the evidence pool
  build_evidence_pool.py     segment videos, attach captions and subtitles
  build_raft_data.py         config-driven train/test JSONL generation
  train_lora.py            * LoRA SFT
  evaluate.py              * generation + metrics
  run_negative_type_sweep.sh Experiment 1 (negative type)
configs/lvbench_prototype.yaml
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,retrieval,train]"
pytest   # failing tests = remaining student tasks
```

`pip install -e ".[dev]"` is enough for the unit tests; `retrieval` and `train` pull in
sentence-transformers and the PyTorch / Hugging Face stack.

## Workflow

1. Pick a task from [`docs/TASKS.md`](docs/TASKS.md) and branch from `main`
   (e.g. `task/1.4-gold-mapping`).
2. Implement the stub until its tests pass. Do not modify the tests; add your own where none exist.
3. Run `ruff check .` and `pytest`, then open a pull request that references the task number.

## Pipeline (LVBench prototype, text-form evidence, proposal §17)

1. Download LVBench `video_info.meta.jsonl` and videos from
   [THUDM/LVBench](https://github.com/THUDM/LVBench) into `data/lvbench/`.
2. `scripts/caption_clips.py` -> timed captions JSONL (`{"video_id", "start", "end", "text"}`).
3. `scripts/build_evidence_pool.py` -> 30 s clips with caption / subtitle text.
4. `scripts/build_raft_data.py --config configs/lvbench_prototype.yaml` -> train/test JSONL.
5. `scripts/train_lora.py`, then `scripts/evaluate.py`.

## Ground rules from the proposal

- **Fairness (§12):** all downstream models are evaluated on the same retriever Top-K.
- **No leakage:** LVBench has no train split; split by video (`test_frac`, `split_seed`).
- **Negative types (§8):** `negative_strategy` accepts a single type or a `+` mixture, e.g.
  `temporal+retriever`.
