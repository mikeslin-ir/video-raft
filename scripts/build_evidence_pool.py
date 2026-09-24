"""Segment videos into fixed-length clips and attach caption / subtitle text.

Captions are expected as JSONL of timed descriptions from any captioner:
    {"video_id": "...", "start": 12.0, "end": 14.5, "text": "a woman in red walks ..."}
Subtitles are optional ``<subtitles_dir>/<video_id>.srt`` files.

Example:
    python scripts/build_evidence_pool.py \
        --lvbench-meta data/lvbench/video_info.meta.jsonl \
        --captions data/lvbench/captions.jsonl \
        --subtitles-dir data/lvbench/subtitles \
        --out data/lvbench/pool_30s.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from video_raft.data import load_lvbench
from video_raft.evidence_pool import attach_timed_text, parse_srt, save_pool
from video_raft.schema import TimeSpan
from video_raft.segmentation import segment_video


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lvbench-meta", required=True)
    ap.add_argument("--captions", help="timed caption JSONL")
    ap.add_argument("--subtitles-dir", help="directory of <video_id>.srt files")
    ap.add_argument("--clip-len", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples, durations = load_lvbench(args.lvbench_meta)
    video_ids = sorted({s.video_id for s in samples})

    captions: dict[str, list[tuple[TimeSpan, str]]] = defaultdict(list)
    if args.captions:
        with open(args.captions) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    captions[r["video_id"]].append((TimeSpan(r["start"], r["end"]), r["text"]))

    pool, missing = {}, []
    for vid in video_ids:
        duration = durations.get(vid) or max((sp.end for sp, _ in captions[vid]), default=0.0)
        if duration <= 0:
            missing.append(vid)
            continue
        clips = segment_video(vid, duration, args.clip_len)
        attach_timed_text(clips, captions[vid], field="caption")
        if args.subtitles_dir:
            srt = Path(args.subtitles_dir) / f"{vid}.srt"
            if srt.exists():
                attach_timed_text(clips, parse_srt(srt.read_text(errors="ignore")), field="asr")
        pool[vid] = clips

    save_pool(pool, args.out)
    n_clips = sum(len(v) for v in pool.values())
    print(f"Wrote {n_clips} clips for {len(pool)} videos to {args.out}")
    if missing:
        print(f"Skipped {len(missing)} videos with unknown duration: {missing[:5]}...")


if __name__ == "__main__":
    main()
