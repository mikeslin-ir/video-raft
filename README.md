# Video-RAFT: evidence selection for long-video multiple-choice QA

This branch (`M2T`) contains the source code of our current method, **M2T-Zall + P1a**. This README is the entry point for a researcher joining the project.

- **Task.** Answer multiple-choice questions about long videos (tens of minutes to hours) with a fixed visual-token budget.
- **Benchmarks.** CG-Bench (our own 7/1/2 video-level split of the step-3 survivors) and LVBench. No speech, subtitles or ASR are used.
- **Reader.** Qwen3-VL-8B-Instruct with a LoRA adapter. The base model is fixed, and adapters may be retrained.

The branch tracks source code, a few small configs, and older files inherited from earlier commits (`examples/` sample files and `PROPOSAL.md`). Data, features, checkpoints, logs and experiment reports live outside the repository (see [Data and paths](#5-data-and-paths)).

## 1. Method in one picture

```
video ──► 30-s clips at 1 fps ──► caption per clip (Qwen3-VL)
question + all options ──► retriever: Qwen3-Embedding-4B over captions ──► top-32 clips
top-32 ──► per-clip features (SigLIP, caption-sentence similarity) ──► S1 relevance score
        ──► Zall: choose 2 "dense" clips jointly
        ──► P1a: if the question names a video time (MM:SS / HH:MM:SS), force that clip into the pair
layout  = 8 thumbnails (one midpoint frame of each R8 clip) + 2 dense clips (up to 12 frames each),
          capped at R8's visual-token budget (8 clips × up to 6 frames)
reader  = Qwen3-VL-8B + M2T LoRA adapter, scored by option-letter log-probability,
          averaged over 4 cyclic rotations of the option order
```

### Definitions
- **R8 (baseline).** The top 8 retrieved clips with up to 6 frames each, read by the nb-s42 adapter.
- **Top-32 pool.** For each question, the study builders keep the archived top 8 and fill the pool with up to 24 more clips in retrieval order. The simple launchers alone return 8 results by default.
- **gain_all(c, o).** The maximum over clip c's frames of `sim(frame, "question + option o") − sim(frame, "question")`, using SigLIP similarity.
- **sentence_joint(c, o).** The maximum cosine similarity, under Qwen text embeddings, between any caption sentence of clip c and "question + option o".
- **S1(c).** A linear clue-relevance score over 13 per-clip features, trained on CG-train clue labels as a residual on the retriever score.
- **Zall pair choice.** For every option pair (p, q), compute `d_pq[c]` as the mean of the across-pool z-scored differences `gain_all(c,p) − gain_all(c,q)` and `sentence_joint(c,p) − sentence_joint(c,q)`. The dense pair is chosen by

  `(i, j) = argmax  z(S1)[i] + z(S1)[j] + mean over option pairs of |d_pq[i] − d_pq[j]|`

  Here `z` standardizes S1 across the question's valid candidate clips, and a constant vector maps to zeros.

  In words, it picks two relevant clips that *disagree most* about the answer options.
- **P1a timestamp rule.** It parses an unambiguous video timestamp, or the midpoint of a supported time range, from the question stem. Clock-time references are skipped.
  - The anchor clip is searched on the full timeline, so it can lie outside the top 32.
  - If a unique anchor is found and is not already in the pair, it replaces the lower-S1 clip of the Zall pair. On an S1 tie, the clip with the earlier retrieval rank is kept.
- **M2T adapter.** The LoRA adapter trained on the mixed layout (8 thumbnails + 2 dense clips), continued from nb-s42. One quarter of each training epoch replays plain R8 inputs.

## 2. Results (accuracy, correct / total)

| Split | R8 | M2T-Zall | M2T-Zall + P1a |
|---|---:|---:|---:|
| LVBench (dev use, 1,549 q) | 852 | 870 | **889** |
| CG-Bench dev (open + held, 520 q) | 274 | 305 | 305 |
| CG-Bench test (922 q)* | 454 | 467 | **468** |

\*The CG test split has been used more than once during development, so this row is descriptive. On it, M2T-Zall + P1a − R8 = +14 questions (89 fixes, 75 breaks). That is +1.5 pp with a whole-video bootstrap 95% CI of [−1.0, +4.2] pp. All confidence intervals resample whole videos (5,000 draws, seed 42).

## 3. Code map

The tracked code is what the lab runs that produced these results import and launch. These are *lab replay* entry points: they reproduce our runs on our server and are not a turnkey pipeline (see the prerequisites below). It lives partly in the package folders and partly in dated study folders under `outputs/`. Studies are named `<topic>_<YYYYMMDD>`. Only their source files are tracked; everything else under `outputs/` is ignored.

| Stage | Entry points |
|---|---|
| Frames + captions | `scripts/prepare_data.py --stage extract-frames`, `scripts/caption_clips.py` (both symlinks into `data_script/`) |
| Top-32 retrieval | `launcher/retrieve_cgbench_simple.sh`, `launcher/retrieve_lvbench_simple.sh` → `launcher/retrieve_evidence.sh` → `data_script/construct_evidence.py`; CG new split `outputs/baseline_newsplit_20261126/prepare_inputs.py`; LVBench `outputs/budget_lv_20261128/candidates.py` |
| nb-s42 reader adapter | `outputs/baseline_newsplit_20261126/launch.py` → `jobs.fit('nb-s42')` → `outputs/solver_retrain_20261122/train_evidence.py` (recipe `outputs/baseline_newsplit_20261126/configs/nb-s42.json`: LoRA r 64, α 128, lr 2e-5, 2 epochs, seed 42) |
| M2T reader adapter | `outputs/zoom_mdr_20261205/launch.py` (stage `m2train`) → `m2_train.py`, `m2_data.py`, `m2_adapter.py` |
| Clip features | SigLIP frame stores `outputs/frame_selector_20261127/frame_features.py`, `outputs/selector_b_20261203/regions.py`; option channels `outputs/peroption_20261130/evidence.py` (gain_all, sentence_joint); LVBench `outputs/budget_lv_20261128/lv_siglip.py`, `outputs/zoom_mdr_20261205/transfer.py` |
| S1 relevance | `outputs/stage1_clue_20261203/fit_clue.py`, `outputs/selector_v4_20261204/features_v4.py`, `outputs/zoom_mdr_20261205/populations.py` (`s1_scores`) |
| **Zall pair** | `outputs/zoom_mdr_20261205/method.py` (`contrast`), `outputs/zoom_mdr_20261205/a5/a5_plan.py` (`pair`) |
| **Layout** | `outputs/zoom_mdr_20261205/layouts.py` (`hybrid`: 8 thumbnails + 2 dense clips at the R8 token budget) |
| **P1a** | `outputs/zoom_mdr_20261205/p1/anchors.py` |
| Reader scoring (4 rotations) | `outputs/zoom_mdr_20261205/context_z.py`, `evaluation_z.py`, `worker.py`, `runtime_z.py` |
| End-to-end runs | dev: `outputs/zoom_mdr_20261205/a5/run_a5.py`, `outputs/zoom_mdr_20261205/p1/run_p1.py`; CG test: `outputs/cgtest_report_20261208/t2_prepare.py` → `run_t2.py` → `t2_score.py` |

The most useful files to read first are `method.py`, `a5/a5_plan.py`, `layouts.py`, `p1/anchors.py` and `populations.py`.

### Protocol code
Many study folders also contain an evaluation-integrity layer. Examples are `gates.py`, `ledger.py`, `holder_z.py`, `t2_guard.py` and `t2_probe.py`, along with registration and receipt checks. This layer:

- commits predictions before any answer key is read;
- blocks access to held-out answer files until that commit;
- pins source hashes;
- manages GPU leases.

It does not change the method. The runners require it, so it is tracked.

## 4. Environment

- **Reader environment:** Python 3.10 (conda env `video-raft`), with torch 2.6.0 + CUDA 12.4, transformers 4.57.6 and peft 0.15.2.
- **Qwen feature-encoder environment:** a separate environment with torch 2.9.1 + CUDA 12.6 and transformers 5.2.0. `outputs/s7_final_20261204/s7_encoders.py` checks these versions.
- `requirements.txt` holds the core training and inference packages. `requirements-frames.txt` covers frame extraction and captioning (FFmpeg/FFprobe are needed for new videos).
- Models come from the Hugging Face cache:
  - Qwen3-VL-8B-Instruct;
  - Qwen3-Embedding-4B;
  - SigLIP.
- Hardware: 4 × RTX A6000 (48 GB). One reader process uses about 23 GB.

## 5. Data and paths

Nothing below is in Git. On the lab server:

| What | Where |
|---|---|
| CG-Bench videos, frames, captions, split `cg_split_20261126` | `/data1/ccchu/dataset/CG-Bench` |
| LVBench videos, frames, captions | `/data2/ccchu/dataset/LVBench` |
| Study artifacts, features, adapters (nb-s42, M2T) | `/data1/ccchu/video-raft/<study>/` and `outputs/<study>/` |
| Model caches (Qwen3-VL-8B, Qwen3-Embedding-4B, SigLIP) | `~/.cache/huggingface/hub`, `/data1/ccchu/hf-cache/hub` |

**Hard-coded paths.** Most study modules hold absolute paths (`/data1/...`, `/data2/...`) and the interpreter path in a small path module. To run elsewhere, edit these modules:

- `outputs/baseline_newsplit_20261126/study.py`
- `outputs/budget_lv_20261128/paths.py`
- `outputs/peroption_20261130/paths.py`
- `outputs/selector_b_20261203/paths_b.py`
- `outputs/selector_v4_20261204/common_v4.py`
- `outputs/stage1_clue_20261203/stage.py`
- `outputs/s7_final_20261204/s7.py`
- `outputs/zoom_mdr_20261205/context_z.py`
- `outputs/zoom_mdr_20261205/a5/a5_common.py`
- `outputs/zoom_mdr_20261205/p1/p1_common.py`
- `outputs/cgtest_report_20261208/t2_common.py`

`launcher/retrieve_evidence.sh` accepts `DATA_DIR`, `MEMORY_DIR`, `OUT` and `PYTHON_BIN`. The GPU dispatchers (`outputs/s7_final_20261204/hardware.py`, `outputs/gpu_hold/common.py`) assume this server's GPU UUIDs and lock directories.

**Prerequisites not in Git.** These are local artifacts on the lab server. Ask the project owner for them.

- **`_t2_dispatch`:** the T2 runner imports this small compiled helper.
- **Registration files:** the A5, P1 and T2 runners check registration and receipt JSON files under each study folder and under `/data1/ccchu/video-raft/<study>/`, and refuse to run without them.
- **Preparation, then `--launch`:** runners first need their prepared plans and requests. They start GPU work only with `--launch`, and `--dry-run` checks inputs without a GPU.
- **Caption prompt:** on a fresh checkout, captioning needs `--data-dir` and an explicit prompt or prompt file, because the default prompt file is not tracked.
- **Frame extraction:** it needs `--dataset`, `--data-dir` and `--out`.

## 6. How to run

All commands below run **from the repository root** with repository-relative script paths. Python puts the invoked script's folder on its import path. The study modules also resolve paths from `__file__` and from fixed lab locations. `context_z.py` adds `outputs/grpo_v5_20261204` (reader wrapper `reader_v5.py`, `v5_common.py`) and `outputs/s7_final_20261204` (`s7.py`, `hardware.py`) to `sys.path`. Other studies are loaded by file path with `module_file(name, path)`.

### 6.1 How the modules connect

```text
S1 fitting
  method.prepare_s1 → v5_common.train_features → features_v4.Engineered.fit → fit_clue.fit
  prepare_s1 writes or reuses the zoom study's s1.json; P1, A5 and T2 apply it with populations.s1_scores

P1 dev (CG open + held, LVBench dev)
  p1/build.py → prepare(split) → plans, pairs and requests for five arms
    M2T-Zall    a5_plan.pair + method.contrast
    M2T-P1a     anchors.select applied to the Zall pair
    M2T-S1      a5_plan.pair with the two highest S1 scores
    M2T-P1b     fitted weights score clip pairs with six features, including contrast
    M2T-P1b-no-contrast   separately fitted weights on the five non-contrast features
  registration → run_p1.py (dry run) → run_p1.py --launch
    → reuse archived reads or dispatch p1/worker.py → commit → p1_score.py

A5 LVBench dev
  run_a5.py preflight → a5_plan.prepare → plans and requests (M2T-S1, M2T-Zall, R16)
    M2T-S1 and M2T-Zall use a5_plan.pair; R16 uses density.make_view on the first 16 retrieved clips
  run_a5.py --launch → reads → a5_score.commit → a5_score.score

T2 CG test report
  t2_prepare.py → plans, pairs, frame hashes, requests (Zall via t2_prepare.all_pair + method.contrast; P1a via anchors.select)
  run_t2.py --launch → reuse reads or dispatch worker.py → commit → t2_score.py

Shared pieces
  layouts.hybrid   1 midpoint thumbnail per R8 clip + 2 dense clips, capped at the R8 view's visual-token count
  reader           Qwen3-VL-8B + the arm's LoRA adapter; option-letter log-probs over 4 rotations
                   (P1 and A5 share a5/worker.py load_model and a5_reads.forward_batch; T2 has its own worker.py)
  scorers          verify the committed predictions before reading answers; report fixes/breaks + whole-video bootstrap
```

The R8 column in section 2 comes from the A4 comparator (LVBench dev), the A6 aggregate (CG dev) and T2's four-rotation R8 arm (CG test). P1 scores five M2T arms only.

**Where to start.** Set up the environment (6.2). If the registered adapters, prepared inputs and receipts are installed, go straight to evaluation (6.5). Use 6.4 to retrain the readers. Section 6.3 covers ingesting new videos, plus the builders tied to the archived populations. Study artifacts are spread across `/data1/ccchu/video-raft/<study>/`, the repository's `outputs/`, and the dataset folders in section 5.

### 6.2 Environment

```bash
conda activate video-raft
export PYTHONDONTWRITEBYTECODE=1     # no .pyc writes, also in child Python processes
```

`run_p1.py`, `run_a5.py` and `run_t2.py` require `sys.executable` to be exactly `/home/ccchu/miniconda3/envs/video-raft/bin/python`. The examples also pass `-B`, which turns off bytecode writes. Source pinning is a separate check: it hashes the source files. For Qwen feature jobs, the S7 dispatcher starts `/data2/ccchu/envs/video-raft-qwen35/bin/python`, and the worker checks the registered package versions.

### 6.3 New-video ingestion and archived builders

```bash
# Set MEMORY_DIR to a new frame-output directory, PROMPT_FILE to an existing
# caption prompt file, and OUT to a directory distinct from MEMORY_DIR.
DATA_DIR=/data1/ccchu/dataset/CG-Bench/data        # holds cgbench.json and cg_videos_720p/
python -B scripts/prepare_data.py --stage extract-frames --dataset cgbench \
    --data-dir "$DATA_DIR" --out "${MEMORY_DIR:?set MEMORY_DIR}"
python -B scripts/caption_clips.py --data-dir "$MEMORY_DIR" \
    --prompt-file "${PROMPT_FILE:?set PROMPT_FILE}" --output-dir "$MEMORY_DIR/captions"
DATA_DIR="$DATA_DIR" MEMORY_DIR="$MEMORY_DIR" OUT="${OUT:?set OUT}" \
    bash launcher/retrieve_cgbench_simple.sh
```

Extraction writes 1-fps JPEGs in windows of up to 30 s. Simple retrieval uses `Qwen/Qwen3-Embedding-4B`, with a query of the question plus all options, and returns up to 8 results. If `OUT` is unset, the CG launcher writes to `outputs/cgbench/simple_frames`. For LVBench, use `launcher/retrieve_lvbench_simple.sh`. Its defaults are under `/data2/ccchu/dataset/LVBench`, and it writes to `outputs/lvbench/simple_frames`.

The builders below read **fixed archived inputs**. Pointing the retrieval above at a custom `OUT` does not redirect them.

```bash
# Archived CG split: embeddings, then frozen top-32 pools (the controller requires an empty CUDA_VISIBLE_DEVICES)
CG=outputs/baseline_newsplit_20261126
# Plan mode reads $CG/budget.json and $CG/inventory.json; importing study.py also needs the lab-only
# outputs/solver_retrain_20261122/checkpoints/B1/training_config.json (not in Git).
CUDA_VISIBLE_DEVICES='' python -B "$CG/launch.py" --stage embed            # plan only: GPU estimate
CUDA_VISIBLE_DEVICES='' python -B "$CG/launch.py" --stage embed --launch   # fills missing vectors
CUDA_VISIBLE_DEVICES='' python -B "$CG/launch.py" --stage inputs --launch
# Verifies or builds reader views and writes {train,val,test}-top32.jsonl under the registered CG split's inputs/ directory.

# Archived LVBench population. Requires the study config, archived LVBench query vectors and metadata,
# the RAG and oracle inputs, and retrieval artifacts under outputs/lvbench/simple_frames.
python -B outputs/budget_lv_20261128/candidates.py
# Output: /data1/ccchu/video-raft/budget_lv_20261128/lv/top32.jsonl
```

Feature builders:
- **SigLIP features:** `outputs/frame_selector_20261127/frame_features.py` builds the frame features, and `outputs/selector_b_20261203/regions.py` the region features.
- **Per-option channels (gain_all, sentence_joint):** both modes process train, val and test and need the study's `config.json`. `encoded` needs the static outputs, the `texts.sqlite` corpus, the frame features and the finished SigLIP and Qwen stores. Run them on at most 16 CPUs at niceness 10 or higher:
  ```bash
  PER=outputs/peroption_20261130
  CUDA_VISIBLE_DEVICES='' nice -n 10 taskset -c "${STUDY_CPUS:?set STUDY_CPUS}" python -B "$PER/evidence.py" static
  CUDA_VISIBLE_DEVICES='' nice -n 10 taskset -c "$STUDY_CPUS" python -B "$PER/evidence.py" encoded
  ```
- **S1, archived Stage 1 fit:** `CUDA_VISIBLE_DEVICES='' python -B outputs/stage1_clue_20261203/fit_clue.py` writes `fit.json` and `picks.json` under `/data1/ccchu/video-raft/stage1_clue_20261203/`. The S1 model the method actually uses is `s1.json`, which the zoom study's `method.prepare_s1` writes.
- **LVBench features:** `outputs/budget_lv_20261128/lv_siglip.py` is the shard extractor. `outputs/zoom_mdr_20261205/lvdev/lv_features.py` assembles `lvdev/features/lv-options.npz` with `transfer.reconstruct` and `transfer.persist`, and A5 and P1 read that bank.

### 6.4 Train the readers

```bash
# nb-s42 (R8 reader). The fit stage queues both seeds: nb-s42 on card 2, nb-s43 on card 3.
CG=outputs/baseline_newsplit_20261126
# Fit launch requires verified baseline inputs and both seed configs.
CUDA_VISIBLE_DEVICES='' python -B "$CG/launch.py" --stage fit              # plan only
CUDA_VISIBLE_DEVICES='' python -B "$CG/launch.py" --stage fit --launch
# Recipe: $CG/configs/nb-s42.json

# M2T (continued from nb-s42), two DDP ranks on physical cards 2,3 by default
ZOOM=outputs/zoom_mdr_20261205
python -B "$ZOOM/launch.py" m2train --dry-run               # verifies registered code, prints the budget
# Both launches require registered m2prep inputs. Run the smoke first if the current
# registration lacks successful smoke, restart and parity receipts.
python -B "$ZOOM/launch.py" m2smoke --launch --cards 2,3
python -B "$ZOOM/launch.py" m2train --launch --cards 2,3
```

### 6.5 Evaluate M2T-Zall + P1a

P1, A5 and T2 run a CPU preflight by default, and the preflight can write files. `--launch` turns on GPU work for any reads that are missing. With `--launch`, a committed run skips the reads and goes to scoring after the registration and lock checks. An uncommitted P1 launch requires the `dry-run.json` written by its preflight.

```bash
# P1 dev: CG open 231 + held 289, LVBench dev 1,549
P1=outputs/zoom_mdr_20261205/p1
python -B "$P1/run_p1.py"                           # checks registration + census, writes dry-run.json
python -B "$P1/run_p1.py" --launch --cards 0,1,2,3  # reads prepared requests, commits, runs p1_score.py
# Output: /data1/ccchu/video-raft/zoom_mdr_20261205/p1/summary.json

# A5 LVBench dev: M2T-S1, M2T-Zall and R16, alongside committed A4 comparators
A5=outputs/zoom_mdr_20261205/a5
python -B "$A5/run_a5.py"                           # prepares/verifies views on CPU
python -B "$A5/run_a5.py" --launch                  # default cards 0,1,2,3
# Outputs: /data1/ccchu/video-raft/zoom_mdr_20261205/a5/{dry-run,summary}.json

# T2 CG test report (reporting only). Requires the lab-only _t2_dispatch extension, frozen A3 inputs,
# prepared artifacts, and the amendment-6 registration bound to amendment 5.
T2=outputs/cgtest_report_20261208
# If the prepared artifacts are missing, rebuild them first:
# python -B "$T2/t2_prepare.py"
python -B "$T2/run_t2.py" --dry-run                 # verifies the frozen archive, batches and census
python -B "$T2/run_t2.py" --launch --cards 1,2,3    # explicit subset of the default 0,1,2,3; runs t2_score.py
# To re-score committed predictions separately:
# python -B "$T2/t2_score.py"
# Dry run writes $T2/amendment-5/dry-run.json; scoring writes /data1/ccchu/video-raft/cgtest_report_20261208/summary.json
```

P1, A5 and T2 check the interpreter and their registrations during preflight. All three take a controller lock on launch. P1 and A5 also reserve the requested cards; T2 reserves cards only when predictions still need to be committed. A5 prints an explicit message when a card or controller is busy. Other failures show up as file, checksum or lock exceptions.

### 6.6 Trying a new idea

1. **Create a new study** with its own code, artifact and registration paths. Use `outputs/zoom_mdr_20261205/p1/` as the reference. A copied `p1/` resolves its parent folder as the study and expects the zoom modules there, so bind the zoom, A4, A5 and A6 dependencies explicitly.
2. **Add the new arm** to the study's builder, request inventory, prediction binding and scorer. Build fresh plans and requests under the new artifact root. Changing the selection calls alone can replay an old plan or fail a parity check. Keep `layouts.hybrid`, its token cap and the reader unchanged, so the result is comparable with the archived controls.
3. **Register, then run.** Write the decision rule (for P1 this is `P1-prereg.md`) before any scoring. `run_p1.py --register` requires each split's prepared `plan.json`, `pairs.json`, `requests.json` and `source-jpegs.json`, plus the study's `model.json`, `fit-diagnostics.json` and `pair-reproduction.json`. After registration, run the CPU preflight, then `--launch`.
4. **Develop on dev data only:** CG fit/open/held and LVBench dev (section 7).
5. **Track the new source** with `git add -f outputs/<study>/<file>.py`.

## 7. Ground rules for experiments

- **Development data.** Use only CG fit/open/held and the LVBench dev questions. The CG test split is for reporting only.
- **Answer keys.** Never open them before predictions are committed. The runners enforce this.
- **Pre-registration.** Register an experiment's decision rule *before* scoring it. Report fixes/breaks and whole-video bootstrap CIs, not accuracy alone.
- **What not to commit.** Do not commit data, features, checkpoints, logs or answer files. `.gitignore` ignores all of `outputs/` except the tracked source files; add a new source file with `git add -f`.

## Third-party code

- **CLEAR:** `outputs/stage0v3_20261202/third_party/CLEAR/` holds two vendored source files under the MIT license (included).
- **Sealing:** `utils/mdf_sampling.py` is an adaptation of the Most Dominant Frames sampler from declare-lab/Sealing. Its provenance is stated in the file header. Check Sealing's license before any public release.
