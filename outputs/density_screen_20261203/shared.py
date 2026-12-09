"""Use the exact Stage 0 v3 and pilot modules, without writing their bytecode."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
STAGE0 = CODE.parent / 'stage0v3_20261202'
sys.path.append(str(STAGE0))
from protocol import CFG, CPU, SPLIT, POOL, PILOT, read, save, require, object_hash, shifts, sha
from stage0_vendor.common import atomic, cpu_only

ART = Path('/data1/ccchu/video-raft') / CODE.name
OLD = ART.parent / STAGE0.name
FRAMES = ART.parent / 'frame_selector_20261127/manifests/val.json'
