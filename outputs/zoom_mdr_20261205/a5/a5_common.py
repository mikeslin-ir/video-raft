"""A5 input boundary, immutable inputs and reader configuration."""
import os
import sys
from contextvars import ContextVar
from pathlib import Path

CODE = Path(__file__).resolve().parent
HERE = CODE.parent
ART = Path('/data1/ccchu/video-raft') / HERE.name
A4 = ART/'lvdev'
ROOT = ART/'a5'
GOLD = A4/'outcomes.json'
_gold_access = ContextVar('a5_gold_access', default=False)

def allowed(path):
    parts = path.parts
    name = path.name.lower()
    flat = str(path).lower().replace('_','-')
    if ('video-mme' in flat or 'videomme' in flat or name in ('lvbench_rag.jsonl','answers-locked.jsonl') or
        ('budget-lv-' in flat and name=='labels.json') or
        ('/dataset/lvbench/' in flat and '/merit-data/frames/' not in flat) or
        ('/dataset/cg-bench/' in flat and 'test' in flat) or
        (('test' in parts or name.startswith(('test.','test-','evidence-test.','test_')))
         and ('/data1/' in flat or '/outputs/' in flat) and name != 'test_a5.py')):
        raise PermissionError('Forbidden A5 input ' + str(path))
    if path.parent == A4 and name in ('outcomes.json','questions.json','summary.json'):
        if path != GOLD or not _gold_access.get():
            raise PermissionError('A4 gold is restricted to the committed A5 scorer')

def guard(event, args):
    if event in ('open','os.listdir','os.scandir','sqlite3.connect') and isinstance(args[0], (str,bytes,os.PathLike)):
        name = os.fsdecode(args[0])
        if name.startswith('file:'):
            from urllib.parse import urlsplit, unquote
            name = unquote(urlsplit(name).path)
        path = Path(name)
        allowed(path)
        allowed(path.resolve())

sys.addaudithook(guard)
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE/'lvdev'), str(HERE)]
from a4_common import BASELINE, DIGEST, SIZE, archive_lookup, check, key, module_file, read, s7, sha, signed, verified

for var, sub in [('TMPDIR','tmp'), ('MPLCONFIGDIR','mpl'), ('TORCHINDUCTOR_CACHE_DIR','inductor'),
                 ('TRITON_CACHE_DIR','triton'), ('CUDA_CACHE_PATH','cuda')]:
    os.environ[var] = str(ROOT/'runtime'/sub)
(ROOT/'runtime/tmp').mkdir(parents=True,exist_ok=True)
import tempfile
tempfile.tempdir = str(ROOT/'runtime/tmp')
import runtime_z

S1, ZALL, R16 = NEW = ('M2T-S1','M2T-Zall','R16')
Z = 'M2T-Z'
STAGES = {S1:'s1/trained', ZALL:'zall/trained', R16:'r16/base'}

def hardware():
    import hardware as hw
    hw.ART, hw.CODE = ROOT, CODE
    return hw

def reader(arm):
    r = runtime_z.setup(STAGES[arm])
    check(r.reader_id() == (BASELINE if arm == R16 else DIGEST), 'Unexpected reader')
    r.ROOT, r.hardware = ROOT, hardware
    r.archive = lambda cell,k,n,*args: archive_lookup(r,(A4,),cell,k,n)
    hardware()
    return r

def registration():
    packet = CODE/'registration.A5.json'
    files = {line.split()[1]:line.split()[0] for line in (CODE/'A5-prereg.sha256').read_text().splitlines()}
    check(files == {p.name:sha(p) for p in (packet,CODE/'A5-prereg.md')}, 'A5 registration drift')
    for path,digest in verified(packet)['pins'].items():
        check(sha(Path(path)) == digest, 'A5 frozen input drift ' + path)
    return sha(packet)

def blind_rows():
    from v5_common import s7_freeze
    binding = verified(A4/'commit.json')
    rows = verified(A4/'blind-questions.json')
    population = s7_freeze()['uid_hashes']['lvbench']
    a4_score = module_file('a5_parent_scoring',HERE/'lvdev/scoring.py')
    preds,expected = a4_score.prediction_binding(A4,rows,sha(HERE/'registration.A4.json'),population)
    check(len(rows)==SIZE and binding==expected and verified(A4/'predictions.json')==preds,
          'A4 blind commit mismatch')
    return rows
