"""Read-only imports from the frozen baseline and encoder studies."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'baseline_newsplit_20261126'
ENC = HERE.parent / 'encoder_check_20261126'
DATA = Path('/data1/ccchu/video-raft/frame_selector_20261127')
sys.path[:0] = list(map(str, (HERE, BASE, ENC)))
import study as baseline
import jobs as baseline_jobs
from common import VARIANTS, atomic_path, indexed, read, rows, save, digest

ENCODERS = {'clip-l14': ('clip', 768), 'siglip': ('siglip', 1152)}
KINDS = ('gold', 'top8')
SPLITS = tuple(baseline.COUNTS)
CONFIG = HERE / 'config.json'


def text_variant(cfg):
    variant = cfg.get('text_variant', 'question_options')
    if variant not in VARIANTS:
        raise ValueError(f'text_variant must be one of {VARIANTS}, got {variant!r}')
    return variant


def require_cpu():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES="" for CPU work')


def run_dir(encoder):
    return DATA / encoder


def tag(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:16]
