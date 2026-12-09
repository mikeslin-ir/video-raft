"""S7 guarded worker. Qwen's separate runtime only imports its encoder."""
import os
import sqlite3
import sys
from contextlib import closing
from context_z import ART, HERE, OUT, check, module_file

def run(stage,task,card):
    from contextlib import nullcontext
    from gates import install_guard,prediction_only
    install_guard()
    with (prediction_only() if stage.startswith(('smoke/','m2smoke/')) else nullcontext()):
        run_guarded(stage,task,card)

def run_guarded(stage,task,card):
    import hardware
    from gates import authorize,registration
    parts = stage.split('/')
    check(all(name not in ('', '.', '..') for name in parts), 'Invalid worker stage path')
    part = parts[0]
    if part in ('test','lvbench'):
        reader = task == 'reader' and len(parts) == 2 and parts[1] in ('base','followup','trained')
        encoder = stage == 'lvbench' and task in ('qwen','siglip')
        check(reader or encoder, 'Invalid protected worker stage')
        check(not (ART/part/'decision.json').exists(), 'Protected stage already completed')
    from ledger import verify
    verify(part,data=False)
    authorize(part)
    if part in ('test','lvbench') and task=='reader':
        from gates import protected_views
        from context_z import verified
        protected_views(part,parts[1],verified(ART/stage/'plan.json'))
    hardware.ART,hardware.CODE = ART/'m2-controller' if part=='m2smoke' else ART,HERE
    hardware.guard(card)
    if stage in ('smoke/parity','m2smoke/parity') and task=='reader':
        from smoke_probe import worker
        process = worker(stage)
    elif task=='reader':
        from runtime_z import setup
        process = setup(stage).processor_job(stage)
    else:
        check(stage in ('lvbench','smoke/lvbench') and task in ('qwen','siglip'),'Unexpected encoder')
        import s7_features as f
        f.ART = ART/stage if part=='smoke' else ART
        make_encoder = module_file('s7_encoder_worker',OUT/'s7_final_20261204/worker.py').encoder
        if stage=='smoke/lvbench' and task=='qwen':
            from smoke_recovery import recovery_encoder
            if card==0 and (ART/stage/'lost.json').exists() and not (ART/stage/'recovered.json').exists():
                raise SystemExit(75)
            process = recovery_encoder(card,make_encoder,registration())
        else:
            process = make_encoder(task,registration())
    with closing(sqlite3.connect(ART/stage/(task+'-queue.sqlite'),timeout=120)) as db:
        drain(db,card,process,lambda:hardware.clear(card,os.getpid()))

def drain(db,card,process,admitted):
    while admitted():
        with db:
            db.execute('begin immediate')
            job = db.execute('select id,payload from jobs where owner is null and done=0 order by id limit 1').fetchone()
            if job is None:
                return
            db.execute('update jobs set owner=? where id=?',(card,job[0]))
        import json
        process(json.loads(job[1]))
        with db:
            db.execute('update jobs set done=1 where id=?',(job[0],))
    raise SystemExit(75)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
