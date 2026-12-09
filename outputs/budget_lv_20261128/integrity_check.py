"""Read-only SHA256 inventory. Record symlinks separately from pinned artifact roots."""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
ART = Path('/data1/ccchu/video-raft') / CODE.name
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
NAMES = ['clip_selector_20261128', 'frame_selector_20261127', 'baseline_newsplit_20261126',
         'baseline2_20261128', 'cg_split_20261126']
ROOTS = [CODE.parent / n for n in NAMES] + [ART.parent / n for n in NAMES] + [
    CODE.parent/'lvbench', SPLIT, ROOT/'VTS/metadata/inputs', ROOT/'VTS/metadata/oracle_distractors_s42']

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def snapshot(phase):
    folder = ART/'integrity'
    folder.mkdir(exist_ok=True)
    all_files = {}
    live = ART.parent/'baseline2_20261128'
    roots = [r for r in ROOTS if phase != 'fix1' or r != live]
    for root in roots:
        assert root.is_dir()
        for parent, dirs, files in os.walk(root):
            for name in dirs + files:
                p = Path(parent, name)
                mode = p.lstat().st_mode
                all_files[str(p)] = (sha(p) if stat.S_ISREG(mode) else
                                     os.readlink(p) if stat.S_ISLNK(mode) else stat.S_IFMT(mode))
    dest = folder/f'{phase}.json'
    print('readlink -f', dest.resolve(), flush=True)
    with dest.open('x' if phase=='before' else 'w') as f:
        json.dump(all_files, f, sort_keys=True)
    if phase in ('after','fix1'):
        before = json.loads((folder/'before.json').read_text())
        if phase=='fix1':
            before = {p:v for p,v in before.items() if not Path(p).is_relative_to(live)}
        changed = sorted(k for k in before.keys() | all_files.keys() if before.get(k)!=all_files.get(k))
        for k in changed:
            print('CHANGED', k)
        by_root = {str(root):sum(Path(k).is_relative_to(root) for k in changed) for root in roots}
        differences = {k:{'before':before.get(k),'after':all_files.get(k)} for k in changed}
        summary = dict(before=len(before),after=len(all_files),by_root=by_root,
                       full_tree_equal=not changed,live_baseline2_changes=sum(Path(k).is_relative_to(live) for k in changed),
                       changed=differences)
        audit = folder/('fix1-comparison.json' if phase=='fix1' else 'comparison.json')
        if phase=='fix1':
            summary.pop('live_baseline2_changes')
            summary['excluded_live_root'] = str(live)
            print('Excluded running artifact root',live)
        audit.write_text(json.dumps(summary,indent=2)+'\n')
        print('readlink -f',audit.resolve())
        for root,n in by_root.items():
            print(root,'changed entries',n)
        print('Protected entries', len(all_files), 'changed', len(changed))
        return not changed
    print('Protected entries', len(all_files))
    return True

if __name__=='__main__':
    assert sys.argv[1] in ('before', 'after', 'fix1')
    sys.exit(0 if snapshot(sys.argv[1]) else 1)
