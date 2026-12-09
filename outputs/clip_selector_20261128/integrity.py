import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = Path('/data1/ccchu/video-raft/clip_selector_20261128')
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
ROOTS = [HERE.parent / name for name in ('selector32_grpo_20261125', 'frame_selector_20261127', 'baseline_newsplit_20261126')] + [SPLIT]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def snapshot():
    out = {}
    for root in ROOTS:
        for path in sorted(root.rglob('*')):
            key = str(path.relative_to(root.parent))
            if path.is_symlink():
                out[key] = 'link:' + str(path.readlink())
            elif path.is_file():
                out[key] = sha(path)
    return out


if __name__ == '__main__':
    side = sys.argv[1]
    if side not in ('before','after','fix1-before','fix1-after'):
        raise ValueError(side)
    path=ART/(side+'.json')
    if side.endswith('before') and path.exists():
        raise FileExistsError('The original protected snapshot is already recorded')
    data = snapshot()
    path.write_text(json.dumps(data,indent=2))
    if side.endswith('after'):
        prefix = side.removesuffix('after')
        before = json.loads((ART/(prefix+'before.json')).read_text())
        result={}
        for root in ROOTS:
            keys=[k for k in sorted(before.keys()|data.keys()) if k.startswith(root.name+'/')]
            changes={k:dict(before=before.get(k),after=data.get(k)) for k in keys if before.get(k)!=data.get(k)}
            result[root.name]=dict(before=sum(k in before for k in keys),after=sum(k in data for k in keys),changes=changes)
        (ART/(prefix+'integrity.json')).write_text(json.dumps(result,indent=2)+'\n')
        for root,r in result.items():
            print(root,r['before'],r['after'],list(r['changes']) or 'unchanged')
        sys.exit(int(any(r['changes'] for r in result.values())))
