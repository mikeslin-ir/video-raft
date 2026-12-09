"""S7 paths, immutable artifacts and the label-free input boundary."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import sys
import tempfile

CODE = Path(__file__).resolve().parent
OUT = CODE.parent
BASE = Path('/data1/ccchu/video-raft')
ART = BASE / CODE.name
S1 = BASE / 'stage1_clue_20261203'
CG = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126')
LV = BASE / 'budget_lv_20261128/lv'
PER = OUT / 'peroption_20261130'
DB = BASE / PER.name
DENSITY = OUT / 'density_screen_20261203'
SIZES = dict(open=231, sealed=230, test=922, lvbench=1549)
STAGES = ('sealed', 'test', 'lvbench')
ARMS = ('S1-mixed', 'R2-mixed', 'R8')
FIT_HASH = '193e666a08ecdae9bd8b4cffd44288b83c7a335133dfabe381cecd19b2d8b6b9'
S1_FREEZE = 'c89a06f83393eac77146e61bb6ddcf408dd1b9b6fad1db9c6531a998a3166750'
RULES = dict(sealed_net=[5,1], test_net=[19,19], test_lower_bound_exclusive=0,
             bootstrap_draws=5000, bootstrap_seed=42, bootstrap_unit='video', bootstrap_weight='question',
             mixed_seconds=2.1, r8_seconds=2.98)
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                  TOKENIZERS_PARALLELISM='false')

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
        return h.hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).hexdigest()

def commit(path, obj):
    """Immutable atomic create, including two writers racing to publish."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(json.dumps(obj,ensure_ascii=False,separators=(',', ':'),allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            check(read(path)==obj, 'Existing artifact differs: '+str(path))
    return obj

def qpath(stage):
    return (OUT.parent/'VTS/metadata/inputs/lvbench_rag.jsonl' if stage=='lvbench'
            else CG/('test.jsonl' if stage=='test' else 'val.jsonl'))

HEADER = re.compile(rb'\{"uid": "([0-9]+)", "video_id": "([^"\\]+)", ')
STRING = rb'"(?:[^"\\]|\\.)*"'
PUBLIC = re.compile(rb'(?:"video_type": '+STRING+rb', )?"question": ('+STRING+rb'), "options": (\{(?:"[A-H]": '+STRING+rb'(?:, )?)+\}), ')

def population(stage):
    allowed = None
    if stage in ('sealed','open'):
        path = BASE/'density_screen_20261203/split.json'
        parent = BASE/'density_screen_20261203/freeze.json'
        check(sha(parent)=='a968f9975e00cb0cf0f7c49c3c7f8d323db650a9233242ca3596872659e20cdc' and
              sha(path)==read(parent)['files'][str(path)], 'Split hash')
        allowed = set(read(path)['screen' if stage=='open' else 'holdout']['videos'])
    result = {}
    with qpath(stage).open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        pos = 0
        while pos<len(m):
            h = HEADER.match(m,pos)
            check(h, 'Unexpected question identity schema')
            u,v = (s.decode() for s in h.groups())
            if allowed is None or v in allowed:
                p = PUBLIC.match(m,h.end())
                check(p, 'Unexpected public question prefix: '+u)
                question, options = (json.loads(s) for s in p.groups())
                check(u not in result and sorted(options)==list('ABCDEFGH'[:len(options)]) and
                      4<=len(options)<=8, 'Invalid question/options: '+u)
                result[u] = dict(uid=u,video_id=v,question=question,options=options,retriever='simple')
            nl = m.find(b'\n',h.end())
            pos = len(m) if nl<0 else nl+1
    check(len(result)==SIZES[stage] and (allowed is None or allowed=={r['video_id'] for r in result.values()}),
          'Wrong population '+stage)
    return result

def sources(stage):
    rows = population(stage)
    lv = stage=='lvbench'
    ranks = LV/'top32.jsonl' if lv else CG/'inputs'/('test-top32.jsonl' if stage=='test' else 'val-top32.jsonl')
    pools = OUT/('lvbench' if lv else 'cgbench')/'simple_frames'
    by_uid = {}
    needed = set()
    with ranks.open() as f:
        for r in map(json.loads,f):
            u = r['uid']
            if u not in rows:
                continue
            candidates = r['candidates']
            ids = [c['clip_id'] for c in candidates]
            check(u not in by_uid and rows[u]['video_id']==r['video_id'] and len(set(ids))==len(ids)
                  and 2<=len(ids)<=32 and [c['rank'] for c in candidates]==list(range(1,len(ids)+1)),
                  'Invalid retrieval: '+u)
            by_uid[u] = candidates
            needed.update(ids)
    check(by_uid.keys()==rows.keys(),'Missing ranks')
    clips = {}
    with (pools/'evidence_pool.jsonl').open('rb') as f:
        for line in f:
            cid = line.split(b'"',4)[3].decode()
            if cid in needed:
                r = json.loads(line)
                clips[cid] = {k:r[k] for k in ('clip_id','video_id','start_time','end_time','timestamp','caption','frame_files','source_id') if k in r}
    check(clips.keys()==needed,'Incomplete clip catalog')
    for u,rank in by_uid.items():
        check(all(clips[c['clip_id']]['video_id']==rows[u]['video_id'] for c in rank),'Cross-video candidate')
    return rows,by_uid,clips

def use_density():
    if str(DENSITY) not in sys.path:
        sys.path.insert(0,str(DENSITY))
    import density
    return density
