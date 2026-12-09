"""A4 queue adapter for the A1 worker loop and its registered reader/encoder jobs."""
import os
import sqlite3
import sys
from contextlib import closing
from a4_common import HERE, PHASES, ROOT, check, hardware, install_guard, module_file, reader, registration, s7, verified

def run(stage, task, card):
    install_guard()
    phase = stage.removeprefix('reads/')
    reading = stage == 'reads/' + phase and phase in PHASES and task == 'reader'
    check(reading or (stage == 'features' and task in ('qwen', 'siglip')), 'Invalid A4 worker task')
    identity = registration()
    check(verified(ROOT / 'run.json')['registration'] == identity and
          not (ROOT / 'predictions.json').exists(), 'A4 prediction phase is closed or unregistered')
    hw = hardware()
    hw.guard(card)
    if reading:
        plan = verified(ROOT / stage / 'plan.json')
        check(all(set(q['views']) == {PHASES[phase]} for q in plan['questions'].values()), 'Unexpected A4 view')
        process = reader(stage).processor_job(stage)
    else:
        import s7_features
        s7_features.ART = ROOT
        process = module_file('a4_encoder_worker', s7.CODE / 'worker.py').encoder(task, identity)
    drain = module_file('a4_worker_loop', HERE / 'worker.py').drain
    with closing(sqlite3.connect(ROOT / stage / (task + '-queue.sqlite'), timeout=120)) as db:
        drain(db, card, process, lambda: hw.clear(card, os.getpid()))

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
