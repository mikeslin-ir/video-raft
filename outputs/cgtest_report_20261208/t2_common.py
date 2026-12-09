"""T2 paths, frozen reader setup and fail-closed input boundary."""
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from contextvars import ContextVar
from pathlib import Path, PosixPath

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
AMENDMENT = CODE/'amendment-5'  # Registration used to produce the prediction receipts.
OUT = CODE.parent
ZOOM = OUT/'zoom_mdr_20261205'
DATA = Path('/data1/ccchu/video-raft')
ART = DATA/ZOOM.name
ROOT = DATA/CODE.name
TEST = ART/'test'
CG = Path('/data1/ccchu/dataset/CG-Bench')
BANK = DATA/'peroption_20261130/evidence-test.npz'
POOL = OUT/'cgbench/simple_frames/evidence_pool.jsonl'
NB = '3ecdf58d2be24e1e945c7d6c1bd3fede74f3c1bf6b3824393c0c94f844af8650'
M2T = '02d398593bf1ec82c33e43a15fc824b8125f7cbf923c0ab3d5cd9b89995e7cd0'
R8,C2,Z,S,ZA,P = ARMS = ('R8','C2','M2T-Z','M2T-S1','M2T-Zall','M2T-Zall+P1a')
READERS = {a:NB if a in (R8,C2) else M2T for a in ARMS}
LABEL = 'reporting run on a reused test set; descriptive; no gate decides method choice'
CACHES = (ART,DATA/'grpo_v5_20261204',DATA/'zoom_probes_20261206',
          *(ART/s for s in ('a5','a6','p1','v1','lvdev')))
SOLVER = DATA/'s7_final_20261204/freeze.json'
PROTECTED = (DATA,OUT.parent,Path('/data1/ccchu/dataset'),Path('/data2/ccchu/dataset'))
PHASES = {R8:'base',C2:'followup',Z:'trained'}
PUBLIC = {POOL,BANK,SOLVER,ART/'s1.json',ART/'m2train/finished.json',TEST/'predictions.json',
          TEST/'reader-binding.json',OUT/'peroption_20261130/config.json',
          OUT/'baseline_newsplit_20261126/runs/val/nb-s42/top8/run_config.json',
          ZOOM/'registration.json',ZOOM/'decision-rule.json',
          *(TEST/s/n for s in PHASES.values() for n in
            ('plan.json','requests.json','source-jpegs.json','reader-time.json'))}
# Traversable public directories in the artifact and dataset trees. Derive
# them from public inputs only, so even an extensionless private file gets
# no directory exemption. Shard and frame directories are checked below.
ADAPTERS = (ART/'m2train/adapter',
            *(root/'baseline_newsplit_20261126/checkpoints/nb-s42/adapter' for root in (DATA,OUT)))
FRAMES = CG/'merit-data/frames'
PUBLIC_DIRS = {parent for path in PUBLIC for parent in path.parents}
for directory in (FRAMES, *ADAPTERS, ART/'runtime/tmp', *(root/'scores' for root in CACHES)):
    PUBLIC_DIRS.update((directory, *directory.parents))
# Classify supplied names lexically, including while replaying the A3 receipt.
RAW_NAMES = {'test.jsonl','lvbench_rag.jsonl'}
SCORING_DOCS = {'registration.A2.json','registration.A3.json','registration.plotfix.json',
                'A3-prereg.md','A3-prereg.sha256'}
_permitted_plan = ContextVar('t2_a3_replay',default=None)
_replay_names = ContextVar('t2_a3_setup_names',default=None)
role = None
sys.path[:0] = list(map(str,(ZOOM,ZOOM/'p1',OUT/'s7_final_20261204')))

@lru_cache(maxsize=8192)
def policy_path(value):
    # These are already normalized strings from the guard. Build a Path without
    # calling the public os.fspath wrapper from inside its own policy.
    return PosixPath._from_parsed_parts(*PosixPath._flavour.parse_parts([value]))


def reserved(path):
    name = path.rsplit('/',1)[-1]
    lower = name.casefold()
    if ('sealed' in lower or 'video-mme' in lower or lower in ('val.jsonl','answers-locked.jsonl')):
        raise PermissionError(path)
    if lower in RAW_NAMES:
        raise PermissionError('Raw answer stream '+path)
    if lower in ('outcomes.json','fitrule.json','decision.json') or name in SCORING_DOCS:
        p = policy_path(path)
        replay = ((name=='outcomes.json' and p.parent==TEST) or
                  (name=='decision.json' and p.parent.parent==ART and p.parent.name in ('open','held','test')) or
                  (name=='fitrule.json' and p.parent==ART) or (name in SCORING_DOCS and p.parent==ZOOM))
        if role!='scorer' or _permitted_plan.get() is None or not replay:
            raise PermissionError('Reserved for committed scorer '+path)
        return True
    return False

def check_component(path, opening=False):
    if reserved(path):
        return
    if not any(path.startswith(str(root)+'/') for root in PROTECTED):
        return
    p = policy_path(path)
    if not p.suffix:
        if p in PUBLIC_DIRS or p in PROTECTED:
            return
        if role=='scorer' and _permitted_plan.get() is not None and p.parent==ART and p.name in ('open','held','test'):
            return
        # Python searches package directories in the source tree. Raw study
        # artifacts and datasets reside in the separate data roots.
        if p.is_relative_to(OUT.parent) or p.is_relative_to(FRAMES):
            return
        if p.parent.name=='scores' and p.parent.parent in CACHES and re.fullmatch('[a-f0-9]{2}',p.name):
            return
    # pkgutil probes for <package>.pkg beside modules on sys.path.
    if not opening and p.suffix=='.pkg' and str(p.parent) in sys.path:
        return
    public_input(p, False)

def allowed(p, write=False):
    # Only string and Path operations here. In particular, never ask the
    # filesystem whether an unregistered input happens to be a directory.
    if reserved(str(p)):
        if write:
            raise PermissionError('Read-only scoring input '+str(p))
        return
    public_input(p, write)

def public_input(p, write):
    if not any(p.is_relative_to(root) for root in PROTECTED):
        return
    if role in ('build','runner','dry') and p.is_relative_to(AMENDMENT):
        return
    if role=='build' and p.parent==CODE and p.name=='T2-registration.sha256':
        return
    if p.is_relative_to(ROOT) or (p.is_relative_to(CODE) and not write):
        return
    if role in ('runner','worker') and any(p.is_relative_to(d) for d in (ART/'gpu-locks',OUT/'gpu_hold/release')):
        return
    if write:
        raise PermissionError('Read-only T2 input '+str(p))
    if (p in PUBLIC or p.suffix in ('.py','.pyc','.so') and p.is_relative_to(OUT.parent)
        or p.is_relative_to(FRAMES) and p.suffix=='.jpg'
        or any(p.is_relative_to(adapter) for adapter in ADAPTERS)
        or p.is_relative_to(OUT/'gpu_hold/run')):
        return
    if any(str(p).startswith(str(root)+'/scores/') for root in CACHES) and re.fullmatch(r'[0-9a-f]{64}\.json',p.name):
        return
    raise PermissionError('Outside T2 inputs '+str(p))

def install(name):
    global role
    if name not in ('build','runner','worker','dry','scorer','tests') or role not in (None,name):
        raise PermissionError('Invalid T2 role')
    if role:
        return
    if name!='worker':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    from t2_guard import install_hooks
    install_hooks(check_component, lambda path, write: allowed(policy_path(path), write))
    role = name
    if name=='scorer':
        # A3 asks s7 for its source names while setting up its raw-input guard.
        # Only the replay setup context supplies lexical-only paths.
        import s7
        qpath = s7.qpath
        def source_path(stage):
            names = _replay_names.get()
            if names is not None and _permitted_plan.get() is not None:
                return names[stage]
            return qpath(stage)
        s7.qpath = source_path
    # Legacy imports replace TMPDIR before the processor imports tempfile users.
    # Select T2's writable runtime directory before those imports run.
    runtime()

@contextmanager
def scoring_scope():
    """Grant replay only for the plan whose complete T2 commitment we verified."""
    install('scorer')
    packet=verified(ROOT/'commit.json')
    reg=registration()
    import runtime_z
    runtime()
    from t2_state import collect,prepared,verify_commit
    plan,req,pairs,archive,batches=prepared()
    rows=verified(ROOT/'blind-questions.json')
    verify_commit(plan,rows,verified(ROOT/'predictions.json'),packet,reg)
    check(rows==collect(ROOT,plan,req,pairs,archive,batches,reg),'Receipt-derived predictions disagree')
    token=_permitted_plan.set(packet['plan'])
    try:
        yield plan,rows,packet
    finally:
        _permitted_plan.reset(token)

def require_scoring_scope(plan):
    digest=_permitted_plan.get()
    if role!='scorer' or digest is None or digest!=key(plan):
        raise PermissionError('A3 replay requires the verified T2 scoring scope for this plan')

def runtime():
    for var,sub in [('TMPDIR','tmp'),('MPLCONFIGDIR','mpl'),('TORCHINDUCTOR_CACHE_DIR','inductor'),
                    ('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda')]:
        os.environ[var]=str(ROOT/'runtime'/sub)
    (ROOT/'runtime/tmp').mkdir(exist_ok=True,parents=True)
    tempfile.tempdir=os.environ['TMPDIR']

from s7 import check, commit, key, read, sha

def signed(path,obj):
    return commit(path,dict(payload=obj,sha256=key(obj)))['payload']

def verified(path):
    record=read(path)
    check(key(record['payload'])==record['sha256'],'Digest mismatch '+str(path))
    return record['payload']

def combine(displayed,shifts):
    # A3 evaluation_z.combine with its standard option order.
    import numpy as np
    from hf import align
    return np.mean([align(v,k) for v,k in zip(displayed,shifts,strict=True)],axis=0).tolist()

def shifts(n):
    check(4<=n<=8,'Invalid option count')
    return [n*j//4 for j in range(4)]

def hardware():
    import hardware as hw
    hw.ART,hw.CODE=ROOT,CODE
    return hw

def reader(arm):
    import runtime_z
    r=runtime_z.setup('t2/trained' if READERS[arm]==M2T else 't2/base')
    check(r.reader_id()==READERS[arm],'Reader identity drift')
    r.ROOT,r.hardware=ROOT,hardware
    runtime()
    return r

def cache_id(arm,cell,k):
    return key([READERS[arm],cell,k])

def score_path(root,ident):
    return root/'scores'/ident[:2]/(ident+'.json')

def distribution(path,arm,cell,k,n):
    from reader_v5 import scores_ok
    rec=verified(path)
    check((rec['reader'],rec['cell'],rec['shift'])==(READERS[arm],cell,k),'Receipt binding mismatch')
    scores_ok(rec['displayed'],n)
    return rec

def registration():
    digest=sha(CODE/'T2-prereg.md')
    check((CODE/'T2-prereg.sha256').read_text().split()==[digest,'T2-prereg.md'],'Preregistration drift')
    from importlib.metadata import version
    def anchored(path, stamp):
        raw = path.read_bytes()
        check(stamp.read_text().split()==[hashlib.sha256(raw).hexdigest(),str(path.relative_to(CODE))],
              'Registration file drift '+str(path))
        envelope = json.loads(raw)
        check(key(envelope['payload'])==envelope['sha256'],'Registration payload drift '+str(path))
        return envelope['payload']

    replay=CODE/'amendment-6'
    reg=anchored(replay/'registration.json',CODE/'T2-registration.sha256')
    check(all(version(p)==v for p,v in reg['versions'].items()),'Reader environment changed')
    check(reg['prereg']==digest,'Stale registration')
    for p,h in reg['pins'].items():
        check(sha(Path(p))==h,'Changed registered file '+p)
    # Batch receipts and the completed predictions carry the amendment 5 ID.
    # Authenticate that predecessor independently of the amended scorer pins.
    return key(anchored(AMENDMENT/'registration.json',replay/'previous-registration.sha256'))
