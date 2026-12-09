"""A4 paths, reader identity and private runtime. Importable by both encoder environments."""
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE.parent))
from context_z import ART, HERE, OUT, check, key, module_file, read, sha, signed, verified
import s7

ROOT = ART / 'lvdev'
PACKET = HERE / 'registration.A4.json'
DIGEST = '02d398593bf1ec82c33e43a15fc824b8125f7cbf923c0ab3d5cd9b89995e7cd0'
BASELINE = '3ecdf58d2be24e1e945c7d6c1bd3fede74f3c1bf6b3824393c0c94f844af8650'
ARMS = ('R8', 'C2', 'M2T-Z', 'M2T-Z-fuse')
PHASES = {'base': 'R8', 'followup': 'C2', 'trained': 'M2T-Z'}
SIZE = 1549
for variable, directory in [('TMPDIR', 'tmp'), ('MPLCONFIGDIR', 'mpl'),
                            ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')]:
    os.environ[variable] = str(ROOT / 'runtime' / directory)
(ROOT / 'runtime/tmp').mkdir(parents=True, exist_ok=True)

def registration():
    identity = sha(PACKET)
    expected = {PACKET.name: identity, 'A4-lvdev.md': sha(HERE / 'A4-lvdev.md')}
    stamps = [line.split() for line in (HERE / 'A4-lvdev.sha256').read_text().splitlines()]
    check({name: digest for digest, name in stamps} == expected, 'A4 checksum manifest mismatch')
    packet = verified(PACKET)
    for name, digest in packet['files'].items():
        check(sha(HERE / name) == digest, 'A4 registration drift: ' + name)
    check(packet['adapter_digest'] == DIGEST and packet['arms'] == list(ARMS)
          and packet['questions'] == SIZE and packet['base_reader_digest'] == BASELINE
          and packet['a3_stop_sha256'] == sha(ART / 'test/decision.json')
          and packet['fitrule_sha256'] == sha(ART / 'fitrule.json'), 'A4 design drift')
    return identity

_label_scope = ContextVar('a4_label_access', default=False)

def install_guard():
    protected = {s7.qpath(stage).resolve() for stage in ('test', 'lvbench')}
    lv = s7.qpath('lvbench').resolve()
    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            if path.name in ('test.jsonl', 'lvbench_rag.jsonl') and path.resolve() in protected:
                if path.resolve() != lv or not _label_scope.get():
                    raise PermissionError('Mixed outcome file outside the A4 scoring join')
    sys.addaudithook(guard)

@contextmanager
def label_stream(path):
    token = _label_scope.set(True)
    try:
        stream = path.open('rb')
    finally:
        _label_scope.reset(token)
    with stream:
        yield stream

def hardware():
    import hardware as hw
    hw.ART, hw.CODE = ROOT, CODE
    return hw

def archive_lookup(reader, roots, cell, shift, n):
    ident = reader.cache_key(cell, shift)
    for root in roots:
        path = root / 'scores' / ident[:2] / (ident + '.json')
        if path.is_file():
            receipt = verified(path)
            check((receipt['reader'], receipt['cell'], receipt['shift']) ==
                  (reader.reader_id(), cell, shift), 'Archived reader request mismatch')
            reader.scores_ok(receipt['displayed'], n)
            return receipt['displayed'], dict(archive=str(path), sha256=sha(path))
    return None

def reader(stage):
    from runtime_z import setup
    from v5_common import ROOT as v5
    r = setup(stage)
    check(r.reader_id() == (DIGEST if stage.endswith('/trained') else BASELINE),
          'A4 reader digest mismatch')
    hardware()
    r.ROOT, r.hardware = ROOT, hardware
    roots = (ART, v5, ART / 'smoke')
    r.archive = lambda cell, k, n, *args: archive_lookup(r, roots, cell, k, n)
    return r
