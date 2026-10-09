"""Bounded-memory video sampling for Qwen's existing resize/metadata pipeline."""
from contextlib import contextmanager
from functools import lru_cache, partial
import math
import os
import time


def read_sampled_video(ele):
    import av
    import torch
    from qwen_vl_utils.vision_process import smart_nframes

    path = ele['video']
    if ele.get('video_start') is not None or ele.get('video_end') is not None:
        raise ValueError('sampled reader expects pre-cut clips, not video_start/video_end')
    began = time.perf_counter()
    # Count actual decoded frames rather than trusting absent/inaccurate container
    # metadata. This pass retains no frames and does no RGB conversion.
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        fps = float(stream.average_rate or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'invalid video frame rate: {path}')
        total = sum(1 for _ in container.decode(video=0))
    count = smart_nframes(ele, total_frames=total, video_fps=fps)
    indices = torch.linspace(0, total - 1, count).round().long()
    selected = set(indices.tolist())
    frames = {}
    with av.open(path) as container:
        container.streams.video[0].codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(video=0)):
            if index in selected:
                # PyAV >=17 otherwise creates a thread pool per retained frame.
                # Earlier PyAV versions used single-thread RGB conversion already.
                options = {'threads': 1} if int(av.__version__.split('.')[0]) >= 17 else {}
                frames[index] = torch.from_numpy(frame.to_ndarray(format='rgb24', **options)).permute(2, 0, 1)
            if index >= indices[-1].item():
                break
    if set(frames) != selected:
        raise RuntimeError(f'video changed or decoded inconsistently between passes: {path}')
    video = torch.stack([frames[index] for index in indices.tolist()])
    metadata = dict(fps=fps, frames_indices=indices, total_num_frames=total,
                    video_backend='pyav_sampled')
    # Opt in to per-clip diagnostics; normal training stays quiet.
    if os.environ.get('VIDEO_DECODE_VERBOSE', '0') == '1':
        print(f'[video] {path}: {total} frames, {count} RGB conversions, '
              f'{time.perf_counter() - began:.2f}s', flush=True)
    return video, metadata, count / total * fps


@contextmanager
def sampled_video_reader(cache_dir=None):
    """Use our reader while retaining Qwen resizing and metadata handling.

    Replace the fallback too: a decode error must never invoke the original
    all-frame RGB path. Restore upstream state when this synchronous call ends.
    """
    from qwen_vl_utils import vision_process as vision
    readers = vision.VIDEO_READER_BACKENDS.copy()
    forced = vision.FORCE_QWENVL_VIDEO_READER
    backend_selector = vision.get_video_reader_backend
    fetch_video = vision.fetch_video
    try:
        vision.VIDEO_READER_BACKENDS['pyav_sampled'] = read_sampled_video
        vision.VIDEO_READER_BACKENDS['torchvision'] = read_sampled_video
        vision.FORCE_QWENVL_VIDEO_READER = 'pyav_sampled'
        if os.environ.get('VIDEO_DECODE_VERBOSE', '0') != '1':
            # The upstream selector prints to stderr. We already chose the backend;
            # bypass only its announcement, leaving warnings and errors visible.
            vision.get_video_reader_backend = lru_cache(maxsize=1)(lambda: 'pyav_sampled')
        vision.get_video_reader_backend.cache_clear()
        if cache_dir is not None:
            from .video_cache import fetch_cached_video
            vision.fetch_video = partial(fetch_cached_video, fetch_video, cache_dir)
        yield
    finally:
        vision.VIDEO_READER_BACKENDS.clear()
        vision.VIDEO_READER_BACKENDS.update(readers)
        vision.FORCE_QWENVL_VIDEO_READER = forced
        vision.fetch_video = fetch_video
        vision.get_video_reader_backend = backend_selector
        vision.get_video_reader_backend.cache_clear()
