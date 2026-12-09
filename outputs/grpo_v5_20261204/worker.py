"""One guarded reader (or test region encoder) per admitted card."""
import json
import os
import sqlite3
import sys
from contextlib import closing, nullcontext
from reader_v5 import ROOT, hardware, processor_job


def drain(db, card, process, admitted):
    while admitted():
        with db:
            db.execute('begin immediate')
            job = db.execute('select id,payload from jobs where owner is null and done=0 order by id limit 1').fetchone()
            if job is None:
                return
            db.execute('update jobs set owner=? where id=?', (card, job[0]))
        process(json.loads(job[1]))
        with db:
            db.execute('update jobs set done=1 where id=?', (job[0],))
    raise SystemExit(75)


def run_stage(stage, task, card, hw):
    if stage in ('test/regions','sealed/regions'):
        from region_layout_v5 import region_encoder
        scope = region_encoder(stage.split('/')[0], card)
    else:
        scope = nullcontext(processor_job(stage))
    with scope as process, closing(sqlite3.connect(ROOT/stage/(task+'-queue.sqlite'), timeout=120)) as db:
        drain(db, card, process, lambda: hw.clear(card, os.getpid()))


if __name__ == '__main__':
    from v5_common import install_boundary
    install_boundary()
    stage, task, card = sys.argv[1:]
    card = int(card)
    hw = hardware()
    hw.guard(card)
    if stage.startswith('test/'):
        from evaluation_v5 import decision
        decision()
    from v5_common import validation_access
    scope = validation_access() if stage.startswith(('select/', 'sealed/')) else nullcontext()
    with scope:
        run_stage(stage, task, card, hw)

