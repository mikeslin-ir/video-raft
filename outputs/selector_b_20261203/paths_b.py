"""Reviewed train/open inputs and shared archive code."""
from pathlib import Path
import os
import sys
import hashlib
import tempfile

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
S1CODE = CODE.parent/'stage1_clue_20261203'
UCODE = CODE.parent/'utility_selector_20261203'
sys.path.extend(map(str,(UCODE,S1CODE)))
from stage import (ARCHIVE, ART as S1, BASE, CFG, CPU, DENSITY, SPLIT, OPEN_FEATURES_SHA,
                   archived_input, check_open, read, require, save, atomic, locked_json, sha,
                   object_hash, shifts, module_at)

ART = BASE / CODE.name
U = BASE / UCODE.name
CG = SPLIT.parents[1]
MEM = CG/'merit-data'
TRAIN = BASE/'clip_selector_20261128/features-train.pt'
SIGMODEL = Path('/data1/ccchu/hf-cache/hub')/'models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3'
PINS = {
    S1/'open-features.npz':OPEN_FEATURES_SHA,
    S1/'freeze.json':'c89a06f83393eac77146e61bb6ddcf408dd1b9b6fad1db9c6531a998a3166750',
    U/'rules.json':'74c983515fe4d196b8696d5460b3432dfb3bf33b7aee9480b0286db33e8437f4',
    U/'population.json':'27385fc98f7f08852cf9c658cefd99d6d68d758f531acd7a995df77e7dde4057',
    U/'mixed/pilot/labels.json':'9ea9339e60109635516739077054a822ea92509116286cc8d67b014b9eb5d716',
    U/'mixed/pilot/menu.json':'9318ab3658ca21558772219a465732e5bcbd653351998aca99e63c9aba823e35',
    U/'mixed/pilot/freeze.json':'290ab8d16219c1f0c7325cda2cc6498181419320cca9a9fa49dc054d6d8527e1',
}

def pinned(path):
    require(sha(path)==PINS[path],'Source pin changed '+str(path))
    return read(path)

def order(tag,value):
    return hashlib.sha256(f'SelectorB/42/{tag}/{value}'.encode()).hexdigest()

def write_binary(path, writer):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            if path.exists():
                require(sha(path)==sha(tmp),'Immutable output changed '+str(path))
            else:
                os.link(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)

def pilot_labels(train):
    root=U/'mixed/pilot'
    packet=pinned(root/'freeze.json')
    require(sha(root/'labels.json')==PINS[root/'labels.json'],'Pilot label pin')
    menus=pinned(root/'menu.json')
    pop=pinned(U/'population.json')
    # Use U's loader in a private module. Its original preflight attempts to
    # hash mixed validation files, so authenticate its signed pilot inputs here.
    loader=module_at(UCODE/'scoring.py')
    def verify_pilot(actual):
        require(actual==packet and packet['stage']=='pilot' and packet['density']=='mixed','Wrong U freeze')
        for path in (root/'menu.json',U/'population.json',U/'rules.json'):
            require(packet['files'][str(path)]==PINS[path] and sha(path)==PINS[path],'Pilot input pin')
        return object_hash(packet)
    loader.verify_files=verify_pilot
    def verify_rules():
        require(pinned(U/'rules.json')==loader.RULES,'U rule drift')
    loader.rules=verify_rules
    rows=loader.load_labels('mixed','pilot')
    require(set(rows)==set(pop['pilot'])==set(menus) and len(rows)==256 and len(pop['audit'])==64,'Pilot census')
    for u,r in rows.items():
        require(r['ids']==menus[u]['ids']==train[u]['ids'] and r['video']==train[u]['video'] and
                {a:s['pair'] for a,s in r['scores'].items()}==menus[u]['pairs'] and len(r['scores'])==6,'Pilot alignment')
    return rows

def verify_registration():
    path=ART/'freeze.json'
    require((ART/'freeze.json.sha256').read_text()==sha(path)+'  freeze.json\n','Registration checksum')
    packet=read(path)
    for p,h in packet['files'].items():
        # BEGIN S4-S6 registered extension
        if Path(p) in (CODE/'paths_b.py', CODE/'launch.py', CODE/'signal_b.py'):
            from online.freeze import verify_extension
            verify_extension(Path(p), h)
            continue
        # END S4-S6 registered extension
        require(sha(Path(p))==h,'Registered input changed '+p)
    return sha(path)
