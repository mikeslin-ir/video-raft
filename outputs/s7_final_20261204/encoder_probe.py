"""Replay archived full batches on idle physical GPU 0. Never acquires holder release flags."""
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from hardware import clear, controller, guard
from s7 import ART, CODE, DB, check, commit, key, read, sha
from s7_encoders import BATCH, PYTHON, VERSIONS, WIDTH, batch_encoder, runtime
from s7_state import AMENDMENT, FIX1, frozen, load_signed, signed
from corpus import ro

PROBE = ART/'features/encoder-parity-fix1.json'
TOLERANCE = 1e-6
SAMPLE_IDS = {'qwen': '7945ec99475780e07b1da6416f8f3dcbdcead0f39e8835167f894ab7f390d786',
              'siglip': 'f181d9caa0dd89fa131273a0a7b478656de57726eaf4a36aff8053b63c1ad6b2'}


def sample(name):
    # encode.py initially ordered by id, then stable-sorted by literal text length.
    with closing(ro(DB/'texts.sqlite')) as corpus:
        rows = list(corpus.execute("select id,role,text from texts where role='query' or ?='qwen' order by id", (name,)))
    rows.sort(key=lambda row: len(row[2]))
    full_batches = len(rows)//BATCH
    return [rows[start:start+BATCH] for i in range(1,7)
            for start in [(full_batches*i//7)*BATCH]]


def measure(name, dest):
    guard(0)
    import numpy as np
    batches = sample(name)
    encode = batch_encoder(name)
    errors = []
    roles = Counter()
    ids = []
    with closing(ro(DB/(name+'.sqlite'))) as db:
        for batch in batches:
            check(clear(0,os.getpid()), 'Lost GPU 0 admission')
            raw = encode([(role,text) for _,role,text in batch])
            for (i,role,_), value in zip(batch,raw):
                blob, = db.execute('select vec from vectors where id=?',(i,)).fetchone()
                archived = np.frombuffer(blob,'<f2').astype(np.float32)
                check(archived.shape==(WIDTH[name],), 'Invalid archived vector')
                errors.append(float(np.max(np.abs(value.astype(np.float32)-archived))))
                roles[role] += 1
                ids.append(i)
    commit(dest,dict(runtime=runtime(name),gpu=0,rows=len(ids),ids_sha256=key(ids),roles=dict(roles),
                     exact_vectors=errors.count(0.),max_abs=max(errors)))


def check_results(results):
    check(set(results)==set(PYTHON), 'Missing encoder parity results')
    for name,r in results.items():
        check(r['runtime']==dict(python=PYTHON[name],torch=VERSIONS[name][0],transformers=VERSIONS[name][1])
              and r['ids_sha256']==SAMPLE_IDS[name] and r['gpu']==0 and r['rows']==6*BATCH and sum(r['roles'].values())==r['rows']
              and set(r['roles'])==({'query','document'} if name=='qwen' else {'query'})
              and 0<=r['max_abs']<=TOLERANCE, f'{name} archived-vector parity failed: {r}')


def validated_probe(identity):
    check(PROBE.is_file(), 'LVBench requires passing GPU 0 encoder parity')
    record = load_signed(PROBE)
    if record['freeze']!=identity:
        amendment = ART/AMENDMENT
        check(record['freeze']==FIX1 and sha(amendment)==identity and
              read(amendment)['files'].get(str(PROBE))==sha(PROBE), 'Stale encoder parity')
    check_results(record['encoders'])
    return sha(PROBE)


def probe(identity):
    if PROBE.exists():
        return validated_probe(identity)
    check(clear(0), 'GPU 0 unavailable or occupied; cannot establish idle GPU admission')
    def timeout(*_):
        raise TimeoutError('GPU 0 parity probe exceeded 600 seconds')
    prior = signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,600)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            for name,exe in PYTHON.items():
                check(clear(0), 'GPU 0 is no longer idle')
                dest = Path(tmp)/(name+'.json')
                env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0',
                           S7_CONTROLLER=str(os.getpid()))
                p = subprocess.Popen([exe,'-Bu',CODE/'encoder_probe.py','--worker',name,dest],env=env)
                try:
                    while p.poll() is None:
                        check(clear(0,p.pid), 'GPU 0 telemetry unavailable or foreign process present')
                        time.sleep(1)
                    check(p.returncode==0, f'{name} probe exited {p.returncode}')
                finally:
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                results[name] = read(dest)
                print(name,results[name],flush=True)
        check_results(results)
        signed(PROBE,dict(freeze=identity,encoders=results))
        return validated_probe(identity)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,prior)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker' and sys.argv[2] in PYTHON:
        measure(sys.argv[2],Path(sys.argv[3]))
    elif len(sys.argv)==1:
        with controller():
            print(probe(frozen(full=True)))
    else:
        raise SystemExit('Usage: python -Bu encoder_probe.py')
