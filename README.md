# Video-RAFT

Retrieval-augmented fine-tuning with temporal and retriever-aware hard negatives for long-video
QA. See [`PROPOSAL.md`](PROPOSAL.md).

This repo is a scaffold: interfaces, data classes and glue scripts are provided; research
components are stubs marked `TODO(student, Week N)`, and the tests are the acceptance spec.

```text
video_raft/
  data.py        data classes, timestamps, segmentation, gold mapping, evidence pool, LVBench loader
  retrieval.py   retriever interface, embedding retriever, precomputed (MERIT) retriever
  negatives.py   random / temporal / semantic / retriever-aware / combined hard negatives
  examples.py    prompt + target, train examples (gold + negatives), eval examples (Top-K)
  metrics.py     QA accuracy, evidence P/R/F1, Recall@K
scripts/
  prepare_data.py   evidence pool + train/test JSONL from a config
  train.py          LoRA SFT
  evaluate.py       generation + metrics
configs/lvbench.yaml
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"      # add ",train" for sentence-transformers + PyTorch / HF stack
pytest                        # failing tests = remaining tasks
```

Pipeline: put LVBench `video_info.meta.jsonl` and timed captions under `data/lvbench/`, then
`prepare_data.py --config configs/lvbench.yaml` -> `train.py` -> `evaluate.py`.

## Tasks

List all stubs with `rg "TODO\(student"`. A task is done when its tests pass.

**Weeks 1-2: LVBench pipeline**

| Task | Where | Proposal | Tests |
|------|-------|----------|-------|
| LVBench loader: `split_options`, `load_lvbench` | `data.py` | §11.2 | `test_data.py` |
| Captions / subtitles: `parse_srt`, `attach_timed_text`; produce timed captions with a VLM | `data.py` | §5 | `test_data.py` |
| Gold mapping: `temporal_iou`, `map_gold_clips` | `data.py` | §7 | `test_data.py` |
| `EmbeddingRetriever` | `retrieval.py` | §6 | `test_examples.py` |
| `evidence_prf`, `recall_at_k`, `summarize` | `metrics.py` | §14 | `test_examples.py` |
| Temporal negatives + `sample_negatives` | `negatives.py` | §8.2 | `test_negatives.py` |
| `build_example`, `parse_output`, `iter_train_examples`, `iter_eval_examples` | `examples.py` | §9, §12 | `test_examples.py` |
| LoRA SFT, evaluation | `scripts/` | §10, §14 | smoke run |

Milestone: retrieval Recall@K first, then Base / answer-only SFT / random / temporal RAFT.

**Weeks 3-4: harder negatives.** Semantic and retriever-aware negatives (`negatives.py`, §8.3-8.4);
optional combined hardness (§8.5) and explicit evidence loss (`train.py --evidence-loss-weight`,
§10). Milestone: Experiment 1 (negative type).

**Weeks 5-12.** EgoLifeQA loader (§11.1), `PrecomputedRetriever` + MERIT scores (§15),
Experiments 2-5 (§13), Video-MME Long evaluation (§11.3), latency / cost reporting (§14).

## Rules

- Branch per task, open a PR; `ruff check .` and `pytest` must pass for the tests you target.
- Do not edit tests to make them pass; raise disagreements in review.
- All randomness goes through the provided `rng` / `seed`; commit the config with every result.
- Evaluate every model on the same retriever Top-K (§12); split LVBench by video (no leakage).
