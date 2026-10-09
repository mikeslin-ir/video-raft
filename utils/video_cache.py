"""Process-safe, lossless cache of sampled/resized videos before model processing."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import tempfile
import warnings

DEFAULT_VIDEO_CACHE = Path(__file__).resolve().parents[1] / 'cache'
CACHE_VERSION = 1


@lru_cache(maxsize=1)
def runtime_signature():
    from qwen_vl_utils import vision_process as vision
    return {
        'packages': {name: version(name) for name in ('torch', 'torchvision', 'av', 'qwen-vl-utils')},
        'resize_defaults': {name: getattr(vision, name) for name in (
            'MODEL_SEQ_LEN', 'SPATIAL_MERGE_SIZE', 'FRAME_FACTOR',
            'VIDEO_MIN_TOKEN_NUM', 'VIDEO_MAX_TOKEN_NUM')},
    }


def cache_identity(ele, image_patch_size):
    source = Path(ele['video']).resolve(strict=True)
    stat = source.stat()
    return {
        'version': CACHE_VERSION, 'runtime': runtime_signature(),
        'source': str(source), 'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
        'image_patch_size': image_patch_size,
        'options': {k: v for k, v in ele.items() if k not in ('type', 'video')},
    }


def cache_path(cache_dir, identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return Path(cache_dir) / key[:2] / f'{key}.pt'


@contextmanager
def entry_lock(path):
    # flock releases even when a worker is killed. Separate lock files survive
    # atomic replacement of cache files; concurrent DDP workers share the lock.
    import fcntl
    with path.with_suffix('.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def load_entry(path, identity):
    import torch
    try:
        entry = torch.load(path, map_location='cpu', weights_only=True)
    except FileNotFoundError:
        return None
    except (EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        warnings.warn(f'Rebuilding unreadable video cache {path}: {error}')
        return None
    if entry.get('identity') != identity:
        raise ValueError(f'video cache identity mismatch: {path}')
    frames = entry['frames']
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.shape[0] < 1:
        raise ValueError(f'invalid video cache tensor: {path}')
    return frames.float(), entry['metadata'], entry['sample_fps']


def fetch_cached_video(fetch_video, cache_dir, ele, image_patch_size=14,
                       return_video_sample_fps=False, return_video_metadata=False):
    """Wrap upstream fetch_video without changing its return convention."""
    import torch
    if not isinstance(ele['video'], str):
        return fetch_video(ele, image_patch_size=image_patch_size,
                           return_video_sample_fps=return_video_sample_fps,
                           return_video_metadata=return_video_metadata)
    identity = cache_identity(ele, image_patch_size)
    path = cache_path(cache_dir, identity)
    result = load_entry(path, identity)
    if result is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with entry_lock(path):
            result = load_entry(path, identity)
            if result is None:
                (frames, metadata), sample_fps = fetch_video(
                    ele, image_patch_size=image_patch_size,
                    return_video_sample_fps=True, return_video_metadata=True)
                if cache_identity(ele, image_patch_size) != identity:
                    raise RuntimeError(f'video changed during cache construction: {ele["video"]}')
                # Upstream resizes uint8 RGB before casting to float. Preserve the
                # exact values; retain float32 if a future backend returns fractions.
                compact = frames.to(torch.uint8)
                stored = compact if torch.equal(compact.float(), frames) else frames.float()
                entry = dict(identity=identity, frames=stored.contiguous(),
                             metadata=metadata, sample_fps=sample_fps)
                fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
                try:
                    with os.fdopen(fd, 'wb') as stream:
                        torch.save(entry, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                result = frames, metadata, sample_fps
    frames, metadata, sample_fps = result
    output = (frames, metadata) if return_video_metadata else frames
    return (output, sample_fps) if return_video_sample_fps else output
