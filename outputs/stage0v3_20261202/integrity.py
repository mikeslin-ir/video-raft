"""Content hashes of peer studies, the pilot and the published split. Never follow nested links."""
import hashlib
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ART = Path('/data1/ccchu/video-raft') / CODE.name
SPLIT = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def inventory():
    roots = [SPLIT] + [p for base in (CODE.parent, ART.parent)
                       for p in sorted(base.iterdir()) if not p.name.startswith('.')
                       and p.name not in (CODE.name, 'gpu_hold')]
    result, inodes = {}, {}
    for root in roots:
        for folder, dirs, files in os.walk(root):
            for name in dirs + files:
                p = Path(folder, name)
                if p.is_symlink():
                    value = 'link ' + os.readlink(p)
                elif p.is_file():
                    st = p.stat()
                    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
                    if key not in inodes:
                        inodes[key] = sha(p)
                    value = inodes[key]
                else:
                    value = 'directory' if p.is_dir() else 'special'
                result[str(p)] = value
            result[str(root)] = 'directory'
    return result

def check(mode):
    ART.mkdir(exist_ok=True)
    before = ART / 'protected-before.json'
    manifest = inventory()
    payload = json.dumps(manifest, sort_keys=True, indent=1) + '\n'
    if mode == 'before':
        with before.open('x') as f:
            f.write(payload)
    elif mode == 'after':
        (ART / 'protected-after.json').write_text(payload)
        old = json.loads(before.read_bytes())
        changed = [p for p in old.keys() | manifest.keys() if old.get(p) != manifest.get(p)]
        if changed:
            raise RuntimeError(f'{len(changed)} protected changes: {sorted(changed)[:20]}')
    else:
        raise ValueError(mode)
    print(mode, len(manifest), 'protected entries, SHA256', sha(before), flush=True)

if __name__ == '__main__':
    check(sys.argv[1])
