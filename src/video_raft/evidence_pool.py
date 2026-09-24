"""Evidence pool: per-video lists of clips with caption / ASR text, stored as JSONL."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from video_raft.schema import Clip, TimeSpan

EvidencePool = dict[str, list[Clip]]


def save_pool(pool: EvidencePool, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for clips in pool.values():
            for c in clips:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_pool(path: str | Path) -> EvidencePool:
    pool: EvidencePool = defaultdict(list)
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                c = Clip.from_dict(json.loads(line))
                pool[c.video_id].append(c)
    for clips in pool.values():
        clips.sort(key=lambda c: c.span.start)
    return dict(pool)


def parse_srt(text: str) -> list[tuple[TimeSpan, str]]:
    """Parse an .srt file into ``[(TimeSpan, text), ...]``, stripping HTML-like tags."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def attach_timed_text(clips: list[Clip], items: list[tuple[TimeSpan, str]],
                      field: str = "asr") -> None:
    """Write timed text (subtitles or captions) into ``clip.<field>`` (``"asr"`` or
    ``"caption"``) in place. Decide and document how items spanning two clips are assigned."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError
