# Student Tasks

Every task is a stub marked `TODO(student, Week N)` that raises `NotImplementedError`:

```bash
rg "TODO\(student" src scripts
```

A task is done when its tests pass. Where no test exists, write one.

**Provided (do not re-implement):** data classes (`schema.py`), timestamp parsing and fixed-length
segmentation (`segmentation.py`), evidence-pool JSONL I/O (`evidence_pool.py`), the video-level
train/test split and `BuildConfig` (`build.py`), `random_negatives` as a worked example, and the
glue scripts `build_evidence_pool.py`, `build_raft_data.py`, `run_negative_type_sweep.sh`.

## Phase 1: Weeks 1-2, LVBench pipeline

| # | Task | File | Proposal | Tests |
|---|------|------|----------|-------|
| 1.1 | `split_options`, `load_lvbench` | `data/lvbench.py` | §11.2 | `test_pipeline.py::test_split_options`, `test_load_lvbench` |
| 1.2 | Timed captions for LVBench videos | `scripts/caption_clips.py` | §5 | inspect the pool |
| 1.3 | `parse_srt`, `attach_timed_text` | `evidence_pool.py` | §5 | `test_segmentation.py::test_srt_attach` |
| 1.4 | `temporal_iou`, `map_gold_clips` | `segmentation.py` | §7 | `test_segmentation.py` |
| 1.5 | `EmbeddingRetriever` | `retrieval.py` | §6 | `test_pipeline.py::test_end_to_end_build` |
| 1.6 | `evidence_prf`, `recall_at_k`, `summarize` | `metrics.py` | §14 | `test_pipeline.py::test_metrics`, `test_summarize` |
| 1.7 | `temporal_hardness`, `temporal_negatives`, `sample_negatives` | `negatives.py` | §8.2 | `test_negatives.py` |
| 1.8 | `build_example`, `parse_output` | `prompt.py` | §9 | `test_pipeline.py::test_prompt_and_parse`, `test_gold_absent_target` |
| 1.9 | `iter_train_examples`, `iter_eval_examples` | `build.py` | §9, §12 | `test_pipeline.py::test_end_to_end_build` |
| 1.10 | LoRA SFT | `scripts/train_lora.py` | §10, §17 | smoke run on 50 examples |
| 1.11 | Evaluation | `scripts/evaluate.py` | §14 | run on the base model |

**Milestone:** Retrieval Recall@K on LVBench first (if gold is rarely in the Top-K, downstream
numbers are meaningless), then Base, answer-only SFT, random-negative RAFT and temporal-negative
RAFT.

## Phase 2: Weeks 3-4, harder negatives

| # | Task | File | Proposal | Tests |
|---|------|------|----------|-------|
| 2.1 | `semantic_hardness`, `semantic_negatives` | `negatives.py` | §8.3 | `test_negatives.py` |
| 2.2 | `retriever_hardness`, `retriever_negatives` | `negatives.py` | §8.4 | `test_negatives.py` |
| 2.3 | (optional) `combined_negatives` | `negatives.py` | §8.5 | write your own |
| 2.4 | (optional) explicit evidence loss (`--evidence-loss-weight`) | `scripts/train_lora.py` | §10 | write your own |

**Milestone:** full Experiment 1 table (negative type) on LVBench.

## Phase 3: Weeks 5-12

| # | Task | Where | Proposal |
|---|------|-------|----------|
| 3.1 | `load_egolifeqa` | `data/egolife.py` | §11.1 |
| 3.2 | `PrecomputedRetriever` + MERIT score export | `retrieval.py`, new script | §6, §15 |
| 3.3 | Experiments 2-5: retriever strength, distractor count, gold missing, output supervision | configs + scripts | §13 |
| 3.4 | `load_videomme_long` (eval only) | `data/videomme.py` | §11.3 |
| 3.5 | Latency, evidence tokens and cost reporting | `scripts/evaluate.py` | §14 |

## Rules

- Do not edit tests to make them pass. If you think a test is wrong, raise it in review.
- Keep all randomness behind the provided `rng` / `seed` so data builds are reproducible.
- Commit the config file next to every reported result.
