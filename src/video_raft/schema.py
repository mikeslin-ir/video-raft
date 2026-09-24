from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    extra: dict[str, Any] = field(default_factory=dict)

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
        d["start"], d["end"] = self.span.start, self.span.end
        del d["span"]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Clip:
        return cls(
            video_id=d["video_id"],
            clip_id=d["clip_id"],
            span=TimeSpan(float(d["start"]), float(d["end"])),
            caption=d.get("caption", ""),
            asr=d.get("asr", ""),
            extra=d.get("extra", {}),
        )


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
    extra: dict[str, Any] = field(default_factory=dict)
