from __future__ import annotations

import math
import re
from collections.abc import Iterable

from video_raft.schema import Clip, TimeSpan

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
    seconds = round(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def segment_video(video_id: str, duration: float, clip_len: float = 30.0) -> list[Clip]:
    """Split ``[0, duration]`` into consecutive fixed-length clips (last clip may be shorter)."""
    if duration <= 0:
        return []
    n = math.ceil(duration / clip_len)
    return [
        Clip(
            video_id=video_id,
            clip_id=f"{video_id}_clip_{i:04d}",
            span=TimeSpan(i * clip_len, min((i + 1) * clip_len, duration)),
        )
        for i in range(n)
    ]


def temporal_iou(a: TimeSpan, b: TimeSpan) -> float:
    """§7: IoU_time(a, b) = |a ∩ b| / |a ∪ b|."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def map_gold_clips(
    clips: Iterable[Clip],
    gold_spans: Iterable[TimeSpan],
    iou_threshold: float = 0.3,
    min_gold_coverage: float = 0.5,
) -> set[str]:
    """§7: return the IDs of clips that count as gold evidence G.

    Pure IoU >= tau fails for annotations much shorter than a clip (a 7 s span inside a 30 s
    clip has IoU ~0.23), so a clip also counts as gold if it covers at least
    ``min_gold_coverage`` of a gold span. Report sensitivity to ``iou_threshold`` and clip length.
    """
    # TODO(student, Week 1): implement.
    raise NotImplementedError
