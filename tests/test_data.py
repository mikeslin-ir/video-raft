import pytest

from video_raft.data import (
    TimeSpan,
    attach_timed_text,
    format_timestamp,
    load_lvbench,
    load_pool,
    map_gold_clips,
    parse_srt,
    parse_time_range,
    parse_timestamp,
    save_pool,
    segment_video,
    split_options,
    temporal_iou,
)


def test_parse_timestamps():
    assert parse_timestamp("02:52") == 172
    assert parse_timestamp("1:02:03.5") == 3723.5
    assert parse_time_range("33:57–34:04") == TimeSpan(2037, 2044)
    assert format_timestamp(2037) == "33:57"
    assert format_timestamp(3723) == "1:02:03"
    with pytest.raises(ValueError):
        parse_timestamp("abc")


def test_segment_video_last_clip_truncated():
    cs = segment_video("v", 65.0, 30.0)
    assert [(c.span.start, c.span.end) for c in cs] == [(0, 30), (30, 60), (60, 65)]
    assert cs[0].clip_id == "v_clip_0000"


def test_pool_roundtrip(tmp_path, clips):
    clips[1].asr = "bye"
    save_pool({"q01CUy_gwdU": clips}, tmp_path / "pool.jsonl")
    pool = load_pool(tmp_path / "pool.jsonl")
    assert pool["q01CUy_gwdU"][1].asr == "bye"
    assert pool["q01CUy_gwdU"][1].span == clips[1].span


def test_temporal_iou():
    assert temporal_iou(TimeSpan(0, 30), TimeSpan(15, 45)) == pytest.approx(15 / 45)
    assert temporal_iou(TimeSpan(0, 30), TimeSpan(30, 60)) == 0


def test_map_gold_spanning_boundary(clips):
    # 02:52-03:08 straddles clip_0005 (150-180) and clip_0006 (180-210).
    gold = map_gold_clips(clips, [TimeSpan(172, 188)])
    assert gold == {"q01CUy_gwdU_clip_0005", "q01CUy_gwdU_clip_0006"}


def test_map_gold_short_span_inside_clip(clips):
    # 7s span fully inside one clip has IoU < 0.3 but full coverage.
    assert map_gold_clips(clips, [TimeSpan(62, 69)]) == {"q01CUy_gwdU_clip_0002"}


def test_srt_attach(clips):
    srt = "1\n00:00:05,000 --> 00:00:07,000\nhello there\n\n2\n00:00:40,000 --> 00:00:42,000\n<i>bye</i>\n"
    attach_timed_text(clips, parse_srt(srt), field="asr")
    assert clips[0].asr == "hello there" and clips[1].asr == "bye"


def test_split_options():
    stem, opts = split_options("Q?\n(A) x y\n(B) z")
    assert stem == "Q?" and opts == ["A. x y", "B. z"]


def test_load_lvbench(lvbench_meta):
    samples, durations = load_lvbench(lvbench_meta)
    assert durations == {"q01CUy_gwdU": 480.0}
    s = samples[0]
    assert s.uid == "115" and s.answer == "C" and len(s.options) == 4
    assert s.gold_spans[0].start == 172 and s.gold_spans[0].end == 188
    assert samples[1].answer == "A"
