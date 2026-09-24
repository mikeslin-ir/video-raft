# Video-RAFT: Retrieval-Augmented Fine-Tuning with Temporal and Retriever-Aware Hard Negatives for Long-Video Question Answering

## 1. Motivation

Long-video question answering (QA) often requires reasoning over videos spanning tens of minutes or hours. Since processing the full video at inference time is expensive, practical long-video QA systems typically organize the video into lightweight retrievable evidence units and retrieve a small set of candidate clips for each query.

Recent work such as **MERIT** shows that strong retrieval is critical. However, even a strong retriever returns plausible but incorrect evidence: repeated actions at another time, temporally adjacent but irrelevant clips, semantically similar events involving the wrong person or object, and other high-scoring false positives.

This motivates a complementary question:

> **Given noisy retrieved evidence, can the downstream model reliably identify the true supporting evidence and ignore temporally or semantically confusable distractors?**

The original RAFT paradigm trains language models with oracle documents mixed with distractor documents. Video introduces additional temporal and multimodal structure, making hard negatives especially important.

We propose **Video-RAFT**, which trains a student model with **gold/oracle video evidence plus temporal, semantic, and retriever-aware hard negatives**.

The central hypothesis is:

> **Training on realistic video retrieval failures improves evidence discrimination and final QA accuracy under noisy Top-K retrieval.**

## 2. Research Questions

1. Does RAFT-style training transfer effectively from text documents to temporally structured video evidence?
2. Which negative type is most useful: random, semantic, temporal, or retriever-aware?
3. Does hard-negative fine-tuning improve robustness to realistic retrieval false positives?
4. Can Video-RAFT improve a strong retrieval pipeline such as MERIT without modifying the retriever?
5. Does explicit evidence selection improve final QA beyond answer-only fine-tuning?

## 3. Key Contributions

1. **Video-RAFT framework.** We formulate retrieval-augmented fine-tuning for long-video QA using gold video evidence mixed with realistic distractors.
2. **Video-specific hard-negative design.** We systematically study temporal, semantic, and retriever-aware hard negatives.
3. **Retriever-aware training.** We use real retriever false positives as training negatives, better matching test-time errors.
4. **Evidence-aware supervision.** The model learns not only to answer but also to identify relevant evidence.
5. **Robustness analysis.** We evaluate sensitivity to distractor type, distractor count, and retriever strength.
6. **Complementary evaluation with MERIT.** We use MERIT as both a baseline and a strong upstream retriever.

## 4. Overall Framework

### Stage A: Evidence Retrieval

```text
Long Video
   ↓
Temporal Segmentation
   ↓
Evidence Pool / Episodic Memory
   ↓
Retriever
   ↓
Top-K Candidate Evidence
```

### Stage B: Video-RAFT Reasoning

```text
Question + Top-K Candidate Evidence
   ↓
Video-RAFT Student
   ↓
Relevant Evidence Selection
   ↓
Optional Short Rationale
   ↓
Final Answer
```

**Positioning:** MERIT focuses on retrieving the right evidence. Video-RAFT focuses on discriminating the correct evidence from realistic false positives after retrieval.

## 5. Evidence Pool Construction

Split each video into fixed-length temporal segments, e.g. 30-second clips.

```text
Video
 ├── clip_000: 00:00–00:30
 ├── clip_001: 00:30–01:00
 ├── clip_002: 01:00–01:30
 └── ...
```

For each clip, store:

- clip ID
- start/end timestamp
- sampled frames or dense visual caption
- subtitle / ASR text when available
- text or multimodal embedding

### Recommended modalities for the first version

- **Visual:** sampled frames or visual captions
- **Speech/Text:** subtitle / ASR
- **Temporal:** timestamps

Optional later: OCR, audio-event, motion, scene/object features.

## 6. Candidate Retrieval

For question $q$ and evidence segment $e_i$:

$s_i = \mathrm{sim}(f(q), g(e_i))$

The initial candidate set is:

$C_K = \mathrm{TopK}(q)$

Use two retrieval settings:

1. **Simple retriever:** embedding model + ANN / FAISS.
2. **Strong retriever:** MERIT-compatible retrieval.

For fair downstream comparison:

> Use the same retriever and same Top-K candidates for all downstream models.

## 7. Gold Evidence

For datasets with temporal evidence annotations, map the annotated interval to evidence clips.

Let the gold evidence set be:

$G = \{e_i \mid e_i \text{ overlaps the annotated supporting interval}\}$

A temporal-overlap score can be defined as:

$\mathrm{IoU}_{time}(e_i, g_j) = \frac{|e_i \cap g_j|}{|e_i \cup g_j|}$

A clip is gold if:

$\mathrm{IoU}_{time}(e_i, g_j) \ge \tau$

where $\tau$ can be a simple threshold such as 0.3 or 0.5.

## 8. Hard-Negative Construction

### 8.1 Random Negatives

Sample non-gold clips from the same video. These are easy distractors and serve as a baseline.

### 8.2 Temporal Hard Negatives

Sample non-gold clips near the gold evidence in time.

Example if gold is `35:00–35:30`:

```text
34:00–34:30
34:30–35:00
35:30–36:00
36:00–36:30
```

These capture before/after confusion, event-boundary confusion, same-scene confusion, and neighboring-event confusion.

A simple temporal hardness score is:

$h_{temp}(e_i) = \exp(-|t_i - t_G| / \sigma)$

### 8.3 Semantic Hard Negatives

Select highly similar non-gold clips.

$h_{sem}(e_i) = \mathrm{sim}(f(q), g(e_i))$

Choose high-scoring candidates satisfying:

$e_i \notin G$

These may share the same person, object, action, location, scene, or repeated event.

### 8.4 Retriever-Aware Hard Negatives

Run the actual test-time retriever and treat false positives as training negatives.

```text
Question
↓
Retriever Top-K
↓
Compare with Gold Evidence
↓
False Positives
↓
Retriever-Aware Hard Negatives
```

If the retrieved set is $C_K$:

$H_{ret} = C_K \setminus G$

### 8.5 Combined Hardness

Optionally rank negatives using:

$h(e_i) = \alpha h_{sem}(e_i) + \beta h_{temp}(e_i) + \gamma h_{ret}(e_i)$

Fixed weights are sufficient for the first version.


### 8.6 Real Dataset Examples for Hard-Negative Construction

The following examples are based on **real benchmark annotations**. The questions, answers, and time references are taken from the datasets; the labels "semantic hard negative" and "temporal hard negative" are our proposed training construction, not original dataset labels.

#### Example A: LVBench — Repeated Collision Events

A real LVBench sample from video `q01CUy_gwdU` asks:

```text
Question:
What does the woman in red do after she collides with the man?

Answer:
C. She picks up things on the ground on her own

Gold time reference:
02:52–03:08
```

The **same source video** also contains other annotated events:

```text
01:58–02:46
"What happens from 01:58–02:46?"
→ another man/woman collision event

04:42–05:00
"What does the man do after the second collision?"
→ another collision-related event

05:15–05:31
"Why does the man follow the woman in red after they meet for the third time?"
→ another repeated encounter involving the same characters
```

For the question at `02:52–03:08`, this yields realistic negative candidates:

- **Temporal hard negative:** clips immediately before/after `02:52–03:08` that contain the same scene or only part of the event.
- **Semantic / repeated-event hard negative:** `04:42–05:00`, because it is another collision-related event in the same video.
- **Entity / repeated-interaction hard negative:** `05:15–05:31`, because it involves the same man and woman but a different encounter.
- **Retriever-aware hard negative:** any of these clips if the actual retriever ranks them highly for the question.

This illustrates an important video-specific failure mode: repeated events involving the same people can be semantically similar while being temporally incorrect.

Source: LVBench, video `q01CUy_gwdU`, UIDs 115, 117, 120, and 121.

#### Example B: LVBench — Similar Action Context at Different Times

Another real LVBench sample asks:

```text
Question:
What does the protagonist see through the window after she is taken to the utility room?

Answer:
A group of warriors practicing swords

Gold time reference:
33:57–34:04
```

The same video contains other annotated intervals:

```text
40:55–41:01
"Why does the protagonist tie iron to her limbs?"

50:00–50:10
"What does the protagonist wipe her face with when she is knocked to the ground during a solo fight?"
```

For the `33:57–34:04` question:

- nearby clips that do not contain the window observation are **temporal hard negatives**;
- later clips involving the same protagonist and training/fighting context can become **semantic hard negatives** if the retriever scores them highly;
- actual Top-K false positives from MERIT or another retriever become **retriever-aware hard negatives**.

Source: LVBench metadata, UIDs 72, 73, and 75.

#### Example C: EgoLifeQA — Long-Horizon Evidence

A real EgoLifeQA example asks:

```text
Question:
What was the first song mentioned after planning to dance?

Answer:
A. Why Not Dance

Gold evidence:
Day 1, 11:46:59.050
```

Another real EgoLifeQA example asks:

```text
Question:
Which price is closest to what we paid for one yogurt?

Answer:
RMB 3

Gold evidence:
Day 3, 17:00:04.450
```

For these questions, we can construct:

- **Temporal negatives:** nearby clips around the annotated evidence time that do not contain the answer.
- **Semantic negatives:** other clips mentioning songs/dancing or yogurt/prices but referring to different events.
- **Retriever-aware negatives:** high-ranked false positives returned by the actual retrieval system over the multi-hour evidence pool.

EgoLifeQA is particularly useful for testing **long-horizon repeated-event confusion**.

Source: EgoLifeQA benchmark examples from the EgoLife paper/project.


## 9. Training Input and Output

### Input

```text
Question:
What happened after the target event?

Candidate Evidence:

[E1 | 12:00–12:30]
...

[E2 | 35:00–35:30]
...

[E3 | 48:30–49:00]
...

[E4 | 35:30–36:00]
...

Options:
A. ...
B. ...
C. ...
D. ...
```

Important:

- randomize evidence order
- do not always place gold first
- allow multiple gold clips
- vary distractor count

### Minimal Output

```text
Relevant Evidence: E2, E4
Answer: B
```

### Optional Rationale Output

```text
Relevant Evidence: E2, E4

Rationale:
E2 establishes the target event, while E4 shows what occurs immediately afterward.

Answer: B
```

This is short evidence-grounded reasoning, not full agentic trajectory learning.

## 10. Training Objective

Evidence selection loss:

$\mathcal{L}_{evidence} = -\sum_i [z_i \log p_i + (1-z_i)\log(1-p_i)]$

where $z_i \in \{0,1\}$ indicates whether evidence $e_i$ is relevant.

Answer loss:

$\mathcal{L}_{answer} = -\log p_\theta(y \mid q, C_K)$

Joint objective:

$\mathcal{L} = \mathcal{L}_{answer} + \lambda \mathcal{L}_{evidence}$

Optional rationale supervision can be added later.

## 11. Datasets

The experimental design should include the major datasets used by MERIT.

### 11.1 EgoLifeQA

Use for:

- long-horizon video QA
- evidence timestamps
- repeated-event confusion
- retriever-aware hard-negative mining

### 11.2 LVBench

Use for:

- long-video QA
- temporal evidence / clue intervals
- temporal hard-negative mining
- evidence-aware training

This is a good first prototype dataset because gold temporal evidence can be mapped directly to clips.

### 11.3 Video-MME Long

Use for:

- comparison with MERIT
- cross-dataset generalization
- overall long-video QA evaluation

Because question-level gold evidence spans may not always be directly available, it is better suited to evaluation than primary hard-negative training.

## 12. Baselines and Comparison Methods

### Retrieval Baselines

1. Simple embedding retriever
2. MERIT retrieval

### Downstream Baselines

1. Base model
2. Answer-only SFT
3. Oracle-only SFT
4. Random-negative RAFT
5. Semantic-negative RAFT
6. Temporal-negative RAFT
7. Retriever-aware RAFT
8. **Temporal + Retriever-aware Video-RAFT**

### Fairness Rule

```text
Same Retriever
Same Top-K Evidence
Different Training Strategy
```

## 13. Main Experiments

### Experiment 1: Negative Type

```text
Random
vs.
Semantic
vs.
Temporal
vs.
Retriever-Aware
vs.
Temporal + Retriever-Aware
```

### Experiment 2: Retriever Strength

```text
Simple Retriever
vs.
MERIT Retriever
```

### Experiment 3: Distractor Count

```text
K = 4
K = 8
K = 16
K = 32
```

### Experiment 4: Gold Missing

```text
Gold Present
vs.
Gold Absent
```

When gold is absent, optionally require:

```text
Evidence Status: INSUFFICIENT
```

### Experiment 5: Output Supervision

```text
Answer only
vs.
Evidence selection + Answer
vs.
Evidence selection + Short Rationale + Answer
```

## 14. Evaluation Metrics

QA accuracy:

$\mathrm{Accuracy} = \frac{\#\text{correct answers}}{\#\text{questions}}$

Evidence precision:

$\mathrm{Precision} = \frac{|S \cap G|}{|S|}$

Evidence recall:

$\mathrm{Recall} = \frac{|S \cap G|}{|G|}$

Evidence F1:

$\mathrm{F1} = \frac{2PR}{P+R}$

Retrieval Recall@K:

$\mathrm{Recall@K} = \frac{\#\text{questions with gold evidence in Top-K}}{\#\text{questions}}$

Also report:

- accuracy vs. distractor count
- accuracy by negative type
- number of clips passed to the model
- evidence tokens
- latency
- inference cost

## 15. Positioning Relative to MERIT

### MERIT

```text
Long Video
↓
Episodic Memory
↓
Strong Retrieval
↓
Temporal Expansion / Filtering
↓
Answer
```

### Video-RAFT

```text
Long Video
↓
Evidence Pool
↓
Retriever, including MERIT
↓
Top-K Noisy Evidence
↓
Video-RAFT Student
↓
Evidence Discrimination
↓
Answer
```

Core distinction:

> **MERIT improves evidence retrieval. Video-RAFT improves robustness after retrieval.**

The most important comparison is:

```text
MERIT Retriever + Base Generator
vs.
MERIT Retriever + Answer-only SFT
vs.
MERIT Retriever + Video-RAFT
```

## 16. Three-Month Execution Plan

### Weeks 1–2

Start with LVBench:

- dataset parser
- temporal segmentation
- gold evidence mapping
- simple embedding retrieval
- random negatives
- temporal negatives

Run:

- Base
- Answer-only SFT
- Random-negative RAFT
- Temporal-negative RAFT

### Weeks 3–4

Add:

- semantic hard negatives
- retriever-aware hard negatives
- evidence-selection supervision

Obtain the first core result.

### Weeks 5–6

Add EgoLifeQA.

Focus on:

- long-horizon retrieval
- repeated events
- realistic false positives

### Weeks 7–8

Integrate or reproduce MERIT retrieval.

Run:

```text
MERIT + Base Generator
MERIT + Answer-only SFT
MERIT + Video-RAFT
```

### Weeks 9–10

Run ablations:

- negative type
- distractor count
- evidence selection vs. answer-only
- rationale vs. no rationale
- gold present vs. absent
- simple retriever vs. MERIT

### Weeks 11–12

Evaluate on Video-MME Long and finish:

- cross-dataset evaluation
- robustness analysis
- qualitative examples
- failure analysis
- paper writing

## 17. Minimal First Prototype

For the fastest validation, start with text-form evidence:

```text
Question
+
Visual Caption
+
ASR / Subtitle
+
Timestamp
↓
7B-scale LLM
```

Train with LoRA SFT.

After validating the hypothesis, extend to a VLM that directly consumes sampled frames plus textual evidence.

## 18. Expected Outcome

A successful result should show that:

1. random distractors provide limited benefit,
2. temporal and retriever-aware negatives provide stronger gains,
3. Video-RAFT improves evidence selection,
4. performance degrades more slowly as distractor count increases,
5. Video-RAFT still improves downstream QA when paired with MERIT.

The desired conclusion is:

> **Long-video QA requires not only high-recall retrieval, but also downstream models explicitly trained to reject temporally and semantically plausible false evidence.**

## 19. One-Sentence Summary

> **Video-RAFT trains long-video QA models on gold evidence mixed with temporal and retriever-induced hard negatives so that they learn to select trustworthy evidence and remain robust to noisy retrieval.**
