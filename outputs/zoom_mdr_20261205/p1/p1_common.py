"""P1 paths and input policy. Entrypoints install a role before importing the reader."""
import os
import re
import posix
import sys
import tempfile
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlsplit, unquote

CODE = Path(__file__).resolve().parent
STUDY = CODE.parent
OUT = STUDY.parent
DATA = Path('/data1/ccchu/video-raft')
ART = DATA/STUDY.name
ROOT = ART/'p1'
A4, A5, A6 = (ART/s for s in ('lvdev','a5','a6'))
PROBES = DATA/'zoom_probes_20261206'
SIZE = {'open':231,'held':289,'lvbench':1549}
Z,S,B,N,A = ARMS = ('M2T-Zall','M2T-S1','M2T-P1b','M2T-P1b-no-contrast','M2T-P1a')
M2T = '02d398593bf1ec82c33e43a15fc824b8125f7cbf923c0ab3d5cd9b89995e7cd0'
TABLES = {'open':ART/'open/questions.json','held':ART/'held/questions.json','lvbench':A4/'outcomes.json'}
permit = ContextVar('committed_outcome',default=None)
role = None
ROLES = ('fit','build','dry-run','runner','worker','scorer','tests','integrity')
CG = Path('/data1/ccchu/dataset/CG-Bench/splits/cg_split_20261126/inputs')
SAFE = {OUT/'lvbench/simple_frames/evidence_pool.jsonl',
        OUT/'cgbench/simple_frames/evidence_pool.jsonl',DATA/'budget_lv_20261128/lv/top32.jsonl',
        DATA/'selector_v4_20261204/freeze.json',DATA/'selector_b_20261203/catalog.json',
        DATA/'stage1_clue_20261203/open-row-index.json',ART/'m2prep/oof.json',ART/'s1.json',
        ART/'m2train/finished.json',A4/'features/lv-options.npz',A4/'features/lv-options.json',
        DATA/'s7_final_20261204/freeze.json',DATA/'s7_final_20261204/lvbench/baseline-manifest.json',
        A4/'commit.json',DATA/'peroption_20261130/texts.sqlite',DATA/'peroption_20261130/siglip.sqlite'}
for name in ('train','val'):
    SAFE.update((DATA/'peroption_20261130'/f'evidence-{name}.npz',
                 DATA/f'frame_selector_20261127/siglip/features/{name}.sqlite'))
SAFE.update(A4/'features'/f'siglip-{i}.sqlite' for i in range(4))
SAFE.update(DATA/'budget_lv_20261128/lv'/f'siglip-{i}.sqlite' for i in range(2))
for split,trained in [('open','m2open'),('held','held')]:
    SAFE.update([ART/split/'decision.json',ART/split/'base/plan.json',PROBES/split/'requests.json'])
    for folder in (A6/'prepared'/split, ART/trained/'trained', A6/split/'zall/trained'):
        SAFE.update(folder/n for n in ('requests.json','plan.json','batches.json','reader-time.json'))
for folder in (A5/'prepared', A5/'zall/trained',A5/'s1/trained',A4/'reads/base',A4/'reads/trained'):
    SAFE.update(folder/n for n in ('requests.json','plan.json','batches.json','reader-time.json'))
SAFE.add(OUT/'baseline_newsplit_20261126/runs/val/nb-s42/top8/run_config.json')
SAFE.add(OUT/'peroption_20261130/config.json')
for split in ('open','held'):
    SAFE.add(PROBES/split/'m2t/requests.json')
for folder in (ART/'m2open/trained',ART/'held/trained',A4/'reads/trained',
               PROBES/'open/m2t',PROBES/'held/m2t'):
    SAFE.add(folder/'reader-queue.sqlite')
receipts = set()
def allowed(p,write=False):
    s = str(p).casefold()
    if ('videomme' in re.sub('[^a-z0-9]','',s) or 'sealed' in s or 'answers-locked' in s or
        re.search(r'(^|[/_.-])test([/_.-]|$)',s) and (s.startswith(('/data','/tmp')) and
        not (p.is_relative_to(CODE) and p.suffix=='.py')) or p.name in ('lvbench_rag.jsonl','labels.json')):
        raise PermissionError(str(p))
    if p in TABLES.values():
        if role=='scorer' and p==permit.get() and not write:
            return
        raise PermissionError(str(p))
    if p==CG/'train-top8.jsonl' and role=='fit' and not write:
        return
    protected = p.is_relative_to(DATA) or p.is_relative_to(OUT) or '/dataset/' in s
    if not protected or p.is_relative_to(ROOT) or p.is_relative_to(CODE):
        return
    if role in ('runner','worker') and (p.is_relative_to(ART/'gpu-locks') or p.is_relative_to(OUT/'gpu_hold/release')):
        return
    if write:
        raise PermissionError('Read-only input '+str(p))
    if p in SAFE or p in receipts or p.is_dir():
        return
    if (p.is_relative_to(ART/'m2train/adapter') or p.is_relative_to(OUT/'baseline_newsplit_20261126/checkpoints/nb-s42/adapter') or
        p.is_relative_to(DATA/'baseline_newsplit_20261126/checkpoints/nb-s42/adapter') or
        (p.suffix=='.jpg' and '/merit-data/frames/' in s) or
        (p.is_relative_to(OUT) and (p.suffix in ('.py','.pyc') or p.parent==STUDY and p.name=='registration.json'
         or p in (STUDY/'decision-rule.json',STUDY/'a6/open-offsets.json',STUDY/'a6/held-offsets.json')
         or p.is_relative_to(OUT/'gpu_hold/run')))):
        return
    raise PermissionError('Outside P1 inputs '+str(p))

def install(name):
    global role
    if name not in ROLES or role not in (None,name):
        raise PermissionError('Unknown or changed role')
    if role:
        return
    role=name
    sys.dont_write_bytecode=True
    if name!='worker':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    # The open audit event omits dir_fd. Preserve the native syscall and carry
    # its directory into the event, including relative opens through symlinks.
    origin=ContextVar('p1_directory_origin',default=None)
    native=os.open
    def open_at(path,flags,mode=0o777,*,dir_fd=None):
        raw=os.fspath(path)
        token=origin.set((raw,dir_fd))
        try:
            return native(raw,flags,mode,dir_fd=dir_fd)
        finally:
            origin.reset(token)
    os.open=posix.open=open_at
    def audit(event,args):
        if event not in ('open','sqlite3.connect','os.listdir','os.scandir') or not args:
            return
        raw=args[0]
        if isinstance(raw,int):
            try:
                s=os.readlink(f'/proc/self/fd/{raw}').removesuffix(' (deleted)')
            except FileNotFoundError:
                return
            if not os.path.isabs(s):
                return
        else:
            s=os.fsdecode(raw)
        if event=='open' and not os.path.isabs(s) and args[1] is None:
            where=origin.get()
            if where is None or where[0] is not raw:
                raise PermissionError('Unknown native open directory')
            if where[1] not in (-100,None):
                s=os.path.join(os.readlink(f'/proc/self/fd/{where[1]}'),s)
        if s.startswith('file:'):
            s=unquote(urlsplit(s).path)
        write=event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT)
        p=Path(os.path.abspath(s))
        if role=='integrity' and event in ('os.listdir','os.scandir') and any(
                p.is_relative_to(root) for root in (STUDY,ART,PROBES)):
            return
        allowed(p,write)
        real=Path(os.path.realpath(s))
        if real!=p:
            allowed(real,write)
    sys.addaudithook(audit)

sys.path.insert(0,str(STUDY))
def runtime_dirs():
    for var,sub in [('TMPDIR','tmp'),('MPLCONFIGDIR','mpl'),('TORCHINDUCTOR_CACHE_DIR','inductor'),
                    ('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda')]:
        os.environ[var]=str(ROOT/'runtime'/sub)
    (ROOT/'runtime/tmp').mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(ROOT/'runtime/tmp')

def reader():
    import runtime_z
    r=runtime_z.setup('p1/trained')
    if r.reader_id()!=M2T:
        raise ValueError('M2T adapter mismatch')
    r.ROOT,r.hardware=ROOT,hardware
    hardware()
    return r

def hardware():
    import hardware as hw
    hw.ART,hw.CODE=ROOT,CODE
    return hw

def shifts(n):
    if not 4<=n<=8:
        raise ValueError(n)
    return [i*n//4 for i in range(4)]
