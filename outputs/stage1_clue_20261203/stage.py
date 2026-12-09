"""Shared locations and the exact density-screen protocol."""
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
DENSITY = CODE.parent / 'density_screen_20261203'
sys.path.append(str(DENSITY))
from shared import CFG, CPU, SPLIT, POOL, atomic, cpu_only, read, require, save, object_hash, shifts, sha
from split import indexed, locked_json

BASE = Path('/data1/ccchu/video-raft')
ART = BASE / CODE.name
ARCHIVE = BASE / DENSITY.name
SELECTOR = BASE / 'clip_selector_20261128'
EVIDENCE = BASE / 'peroption_20261130'
OPEN_FEATURES_SHA = '814725a4e912a29ff6b8d1815805ea5258642f105f43955b2f77ef3b0717a1a0'
OPEN_CLIPS_SHA = '716ae7901cdfe3deaec269ae6324445034bfcbe444bbe2395c622a65cc8d7e2b'
POLICY = CODE.parent / 'd4_pilot_20261129/vendor/policies.py'
CHECKPOINTS = {
    'E0': ('warm-s42', '64d5af4addefe00f46cb70307b9915ad5c50c4a5a0050c3dcdf88c673a394713'),
    'E1': ('E1-C-f1-const-9a8b2e35f7d569dd', '1d6dced5a9725427c09e1b990f4c32e569ca6c374c1b3c502be5a4bfb9cd3df7'),
}
BASELINES = {'R2-mixed':'R-mixed', 'G2-mixed':'G-mixed', 'R8':'R8',
             'R2-control':'R-control', 'G2-control':'G-control'}
LEARNED = ['NEW-mixed', 'E0-mixed', 'E1-mixed', 'NEW-control']
ARMS = [*LEARNED, *BASELINES]

def module_at(path):
    spec = importlib.util.spec_from_file_location('archive_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def density_freeze():
    path = ARCHIVE/'freeze.json'
    require(sha(path)=='a968f9975e00cb0cf0f7c49c3c7f8d323db650a9233242ca3596872659e20cdc',
            'Unexpected density-screen freeze')
    return read(path)

def archived_input(name):
    path = ARCHIVE/name
    require(sha(path)==density_freeze()['files'][str(path)],'Archived input changed '+name)
    return read(path)

def population_ids():
    questions = archived_input('manifest.json')['questions']
    allowed = {u:q['row']['video_id'] for u,q in questions.items()}
    require(len(allowed)==231 and len(set(allowed.values()))==60 and
            all(u==questions[u]['row']['uid'] for u in allowed), 'Density-screen census')
    return allowed

def check_open(questions):
    require({u:q['row']['video_id'] for u,q in questions.items()} == population_ids()
            and all(u==q['row']['uid'] for u,q in questions.items()), 'Open screen identity')
