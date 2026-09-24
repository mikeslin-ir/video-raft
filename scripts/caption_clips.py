"""Produce timed captions for the evidence pool (proposal Section 5).

Output JSONL, one line per captioned window, consumed by ``build_evidence_pool.py --captions``:
    {"video_id": "...", "start": 12.0, "end": 14.5, "text": "a woman in red walks ..."}

Decisions to make and report: captioner (a VLM such as Qwen2.5-VL), frames per window,
window length vs. clip length, prompt, and cost (GPU hours per video hour).
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=float, default=10.0, help="seconds per caption")
    args = ap.parse_args()
    # TODO(student, Week 1): implement.
    raise NotImplementedError(args)


if __name__ == "__main__":
    main()
