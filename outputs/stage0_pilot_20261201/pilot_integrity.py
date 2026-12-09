"""Hash the full protected trees, including symlink targets as link text."""
import hashlib
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ART = Path('/data1/ccchu/video-raft') / CODE.name
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
ROOTS = [SPLIT] + [base / name for base in (CODE.parent, ART.parent)
                    for name in ('cg_split_20261126', 'rotation_20261129', 'error_audit_20261130')]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot():
    inventory = {}
    for root in ROOTS:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for folder, dirs, files in os.walk(root):
            for name in dirs + files:
                p = Path(folder, name)
                if p.is_symlink():
                    value = 'link ' + os.readlink(p)
                else:
                    value = digest(p) if p.is_file() else 'directory' if p.is_dir() else 'special'
                inventory[str(p)] = value
    return inventory


if __name__ == '__main__':
    before = ART / 'protected-before.json'
    inv = snapshot()
    data = json.dumps(inv, sort_keys=True, indent=1) + '\n'
    if sys.argv[1:] == ['before']:
        with before.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['after']:
        (ART / 'protected-after.json').write_text(data)
        if json.loads(before.read_bytes()) != inv:
            raise RuntimeError('Protected trees changed')
    else:
        raise SystemExit('before | after')
    print(len(inv), 'entries;', digest(before))
