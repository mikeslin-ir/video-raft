"""Paths, immutable outputs and the registered v4 population."""
import hashlib
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
BCODE = WORK.parent / 'selector_b_20261203'
sys.path.insert(0, str(BCODE))
import paths_b as old
from paths_b import (BASE, S1, U, SPLIT, CFG, TRAIN, require, read, sha, object_hash,
                     locked_json, atomic, save, write_binary, shifts, module_at)

ROOT = BASE / WORK.name
CURRENT_AMENDMENT = Path('amendments/0004.json')
AUDIT_DIR = Path('audit/v462')
ACCEPTANCE_DIR = Path('v1/v462')
B = old.ART
SPEC = WORK.parents[1] / 'selector_proposal_v3_archive.md'
EVIDENCE = BASE / 'peroption_20261130'
PILOT = U / 'mixed/pilot'
HISTORY = [PILOT, B/'signal', *[B/f's4/block{i:02}/reader' for i in range(1,7)]]
OPEN_PRIOR = [B/'open', B/'s4/open', B/'s6/k2']
GPU_IDS = {0:'GPU-5a993571-e198-3959-4de1-0168c5e58192',1:'GPU-0a31960b-6d63-e64d-17c0-48450b642da6',
           2:'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a',3:'GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a'}

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def verified_file(path):
    value = sha(path)
    require(path.with_suffix(path.suffix+'.sha256').read_text()==f'{value}  {path.name}\n',
            'Checksum mismatch '+str(path))
    return value

def commit(path, obj):
    locked_json(path,obj)
    stamp = path.with_suffix(path.suffix+'.sha256')
    line = f'{sha(path)}  {path.name}\n'
    if stamp.exists():
        require(stamp.read_text()==line,'Stale digest '+str(path))
    else:
        atomic(stamp,line)
    return obj

def load_commit(path):
    verified_file(path)
    return read(path)

def amendments():
    base=verified_file(ROOT/'freeze.json')
    ledger=load_commit(ROOT/'amendments.json')
    require(ledger==dict(parent=base,entries=[]),'Wrong amendment ledger root')
    head=base
    changes={}
    for i,path in enumerate(sorted((ROOT/'amendments').glob('*.json')),1):
        entry=load_commit(path)
        require(path.name==f'{i:04d}.json' and entry['parent']==head and entry['reason'].strip(),
                'Invalid amendment chain')
        for name,version in entry['code'].items():
            require(Path(name).name==name,'Invalid amendment filename')
            changes[name]=version
        head=verified_file(path)
    return head,changes

def experiment_id():
    return amendments()[0]

def verify_imports():
    # The pinned online extension supersedes three of the original B code files.
    parent=read(B/'freeze.json')['files']
    pins={Path(p):h for p,h in parent.items() if p.endswith('.py')}
    pins.update({BCODE/p:h for p,h in read(B/'online-freeze.json')['files'].items() if p.endswith('.py')})
    for path,expected in pins.items():
        require(sha(path)==expected,'Imported implementation drift '+str(path))

def verify_inputs(packet):
    for p,h in packet['pins'].items():
        if Path(p)==PILOT/'labels.json':
            # Superseded by keyed shift receipts. Preserve its historical pin without opening the aggregate.
            require(old.PINS[Path(p)]==h,'Historical pilot pin drift')
        else:
            require(sha(Path(p))==h,'Input drift '+p)
    verify_imports()

def registration():
    packet=load_commit(ROOT/'freeze.json')
    verify_inputs(packet)
    require((ROOT/CURRENT_AMENDMENT).is_file(),'Pre-V2 defect amendment required')
    _,changes=amendments()
    for name,h in {**packet['code'],**changes}.items():
        require(sha(WORK/name)==h,'Implementation drift '+name)
    for name,h in load_commit(ROOT/CURRENT_AMENDMENT)['verification'].items():
        require(sha(WORK/'verification'/name)==h,'Verification implementation drift '+name)
    return packet
