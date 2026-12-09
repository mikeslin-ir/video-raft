"""Additive frame-density specification and the CPU/worker prompt path."""
from functools import lru_cache
from pathlib import Path

import study
from utils.frame_inference import saved_frame_timestamps

SPEC = study.read(study.HERE / 'frame_density/study.json')
VARIANTS = SPEC['variants']


@lru_cache(maxsize=32768)
def clip_frames(directory, lo, hi):
    files = sorted((p for p in directory.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg')),
                   key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    seconds = saved_frame_timestamps({'frame_paths': files})
    paths = tuple(str(p) for p, t in zip(files, seconds) if lo <= t <= hi)
    if not paths:
        raise ValueError(f'{directory}: no JPEGs in [{lo}, {hi}]')
    return paths


def select_frames(clip, count):
    paths = clip_frames(Path(clip['frame_paths'][0]).parent, clip['start_time'], clip['end_time'])
    # The exporter takes the middle frame for a singleton budget and floors
    # evenly spaced indices (including both endpoints) for larger budgets.
    if count < 1:
        raise ValueError('Frame count must be positive')
    n = min(count, len(paths))
    if n == 1:
        return [paths[len(paths) // 2]]
    return [paths[i * (len(paths) - 1) // (n - 1)] for i in range(n)]


def config(v, d):
    if v not in VARIANTS:
        return study.config(v, d)
    base = study.config('V0', d)
    extra = VARIANTS[v]
    return dict(base | extra, variant=v, collect_no_evidence=False, supplement_ne_from=None,
                max_model_len=extra['max_input_tokens'] + base['max_new_tokens'],
                limit_mm_per_prompt={'image': 8 * extra['frames_per_clip'], 'video': 0},
                mm_processor_kwargs=dict(base['mm_processor_kwargs'], max_pixels=extra['image_max_pixels']))


def build(row, c):
    if c['variant'] in VARIANTS and not c.get('no_evidence'):
        row = dict(row, evidence=[dict(e, frame_paths=select_frames(e, c['frames_per_clip']))
                                  for e in row['evidence']])
    return study.build(row, c)
