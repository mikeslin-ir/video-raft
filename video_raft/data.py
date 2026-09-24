"""Data model, temporal utilities, evidence pool and dataset loaders (proposal §5, §7, §11)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TimeSpan:
    """A closed time interval in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"TimeSpan end ({self.end}) < start ({self.start})")

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def center(self) -> float:
        return 0.5 * (self.start + self.end)


@dataclass
class Clip:
    """One retrievable evidence unit: a fixed-length temporal segment of a video."""

    video_id: str
    clip_id: str
    span: TimeSpan
    caption: str = ""
    asr: str = ""

    @property
    def text(self) -> str:
        parts = []
        if self.caption:
            parts.append(f"Visual: {self.caption}")
        if self.asr:
            parts.append(f"Speech: {self.asr}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["start"], d["end"] = d.pop("span").values()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Clip:
        return cls(d["video_id"], d["clip_id"], TimeSpan(float(d["start"]), float(d["end"])),
                   d.get("caption", ""), d.get("asr", ""))


@dataclass
class QASample:
    """A multiple-choice long-video QA item with optional gold temporal evidence."""

    uid: str
    video_id: str
    question: str
    options: list[str]
    answer: str
    gold_spans: list[TimeSpan] = field(default_factory=list)
    question_type: list[str] = field(default_factory=list)


# --- time and segmentation -------------------------------------------------------------------

_TS_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")


def parse_timestamp(ts: str) -> float:
    """Parse ``MM:SS``, ``HH:MM:SS`` or ``HH:MM:SS.fff`` into seconds."""
    m = _TS_RE.match(ts)
    if not m:
        raise ValueError(f"Unrecognized timestamp: {ts!r}")
    h, mnt, sec = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + float(sec)


def parse_time_range(text: str) -> TimeSpan:
    """Parse a range like ``02:52-03:08`` (hyphen or en dash)."""
    parts = re.split(r"\s*[-–—]\s*", text.strip())
    if len(parts) != 2:
        raise ValueError(f"Unrecognized time range: {text!r}")
    return TimeSpan(parse_timestamp(parts[0]), parse_timestamp(parts[1]))


def format_timestamp(seconds: float) -> str:
    h, rem = divmod(round(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def segment_video(video_id: str, duration: float, clip_len: float = 30.0) -> list[Clip]:
    """Split ``[0, duration]`` into consecutive fixed-length clips (last clip may be shorter)."""
    n = math.ceil(duration / clip_len) if duration > 0 else 0
    return [Clip(video_id, f"{video_id}_clip_{i:04d}",
                 TimeSpan(i * clip_len, min((i + 1) * clip_len, duration))) for i in range(n)]


def video_split(video_id: str, test_frac: float = 0.3, seed: int = 0) -> str:
    """Deterministic video-level split so no video appears in both train and test."""
    h = int(hashlib.sha1(f"{seed}:{video_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"


def temporal_iou(a: TimeSpan, b: TimeSpan) -> float:
    """§7: IoU_time(a, b) = |a ∩ b| / |a ∪ b|."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def map_gold_clips(clips: Iterable[Clip], gold_spans: Iterable[TimeSpan],
                   iou_threshold: float = 0.3, min_gold_coverage: float = 0.5) -> set[str]:
    """§7: return the IDs of clips that count as gold evidence G.

    Pure IoU >= tau fails for annotations much shorter than a clip (a 7 s span inside a 30 s
    clip has IoU ~0.23), so a clip also counts as gold if it covers at least
    ``min_gold_coverage`` of a gold span. Report sensitivity to ``iou_threshold`` and clip length.
    """
    # TODO(student, Week 1): implement.
    raise NotImplementedError


# --- evidence pool ---------------------------------------------------------------------------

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
    for line in Path(path).read_text().splitlines():
        if line.strip():
            c = Clip.from_dict(json.loads(line))
            pool[c.video_id].append(c)
    return {vid: sorted(cs, key=lambda c: c.span.start) for vid, cs in pool.items()}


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


# --- datasets --------------------------------------------------------------------------------

def split_options(question: str) -> tuple[str, list[str]]:
    """Split a question with inline options into ``(stem, ["A. ...", "B. ...", ...])``."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def load_lvbench(meta_path: str | Path) -> tuple[list[QASample], dict[str, float]]:
    """LVBench (§11.2): ``video_info.meta.jsonl`` from https://github.com/THUDM/LVBench.

    Return QA samples (``gold_spans`` from each item's ``time_reference``, answers normalized to
    a bare letter) and a ``video_id -> duration_seconds`` map.
    """
    # TODO(student, Week 1): implement.
    raise NotImplementedError
