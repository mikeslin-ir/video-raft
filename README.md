# Video-RAFT

Retrieval-augmented fine-tuning with temporal and retriever-aware hard negatives for long-video
QA. The research plan, experiments and timeline are in [`PROPOSAL.md`](PROPOSAL.md).

`scripts/` outlines the pipeline; every step is a stub to be implemented:

| Script | Stage | Proposal |
|--------|-------|----------|
| `prepare_data.py` | evidence pool, gold mapping, retrieval, hard negatives, train/test data | §5-§9 |
| `train.py` | LoRA SFT of the Video-RAFT student | §10, §17 |
| `evaluate.py` | QA accuracy, evidence P/R/F1, robustness breakdowns | §13-§14 |

Start with LVBench (§16, Weeks 1-2) and follow the timeline in the proposal.
