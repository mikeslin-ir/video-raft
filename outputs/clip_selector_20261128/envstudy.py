"""Study-private imports. Baseline paths resolve frozen input artifacts only."""
import json
import sys
from functools import lru_cache
from pathlib import Path
from integrity import HERE, ART, SPLIT, sha

ROOT = HERE.parents[1]
BASE = HERE.parent / 'baseline_newsplit_20261126'
FRAME = Path('/data1/ccchu/video-raft/frame_selector_20261127')
VENDOR = HERE / 'vendor'
INPUT = SPLIT / 'inputs'
sys.dont_write_bytecode = True
sys.path.extend(map(str, [VENDOR/'shared', VENDOR/'baseline', VENDOR/'selector', ROOT]))


def read(p):
    return json.loads(Path(p).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def config():
    return read(HERE/'config.json')


@lru_cache(None)
def questions(split):
    with (INPUT/f'{split}-top8.jsonl').open() as stream:
        return {r['uid']: r for r in map(json.loads, stream)}
