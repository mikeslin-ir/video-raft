"""T2 CPU preflight by default, explicit four-card reporting run on launch."""
import _t2_dispatch
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version
from t2_common import (AMENDMENT, ARMS, ART, BANK, CODE, LABEL, OUT, PHASES, POOL, R8, ROOT, SOLVER,
                       TEST, Z, ZOOM, check, hardware, install, key, read, reader, registration,
                       runtime, sha, signed, verified)
from t2_state import collect,commit_predictions,inventory,pending,prepared

PACKAGES=('torch','transformers','numpy','peft','pillow','tokenizers','qwen-vl-utils')
ARTIFACTS=('plan','pairs','requests','archive','batches','source-jpegs','census')

def context_limit(r):
    cfg=r.read(r.v4.CFG)
    limit=min(cfg['max_input_tokens'],cfg['max_model_len'],read(Path(cfg['model'])/'config.json')
              ['text_config']['max_position_embeddings'],r.processor().tokenizer.model_max_length)
    check(limit==32768,'Reader context drift')
    return limit

def calculate():
    plan,req,pairs=[verified(ROOT/(s+'.json')) for s in ('plan','requests','pairs')]
    r=reader(R8)
    reader(Z)
    return inventory(plan,req,pairs,context_limit(r))

def register():
    archive,batches,report=calculate()
    for name,packet in [('archive',archive),('batches',batches),('census',report)]:
        path=ROOT/(name+'.json')
        if path.exists():
            check(verified(path)==packet,'Registered census drift '+name)
        else:
            signed(path,packet)
    sources={*CODE.glob('*.py'),CODE/'T2-prereg.md',CODE/'T2-prereg.sha256',
             CODE/'verify_integrity.sh',CODE/'t2_dispatch.c',Path(_t2_dispatch.__file__),
             AMENDMENT/'previous-registration.sha256',
             *(ROOT/(name+'.json') for name in ARTIFACTS),BANK,POOL,SOLVER,
             ZOOM/'registration.json',ART/'s1.json',TEST/'predictions.json',TEST/'reader-binding.json',
             *(TEST/s/n for s in PHASES.values() for n in ('plan.json','requests.json','source-jpegs.json','reader-time.json')),
             ZOOM/'worker.py',ZOOM/'launch.py',ZOOM/'p1/run_p1.py',ZOOM/'p1/anchors.py',
             OUT/'grpo_v5_20261204/release_v5.py',OUT/'s7_final_20261204/hardware.py',
             OUT/'s7_final_20261204/s7_encoders.py',OUT/'gpu_hold/common.py'}
    # Pin imported project code, including the modules used only by workers or the scorer.
    import ledger,holder_z,s7_encoders,t2_score
    sources.add(ZOOM/'p1/p1_common.py')
    # Preserve the historical dependency pins without executing outcome-side modules.
    sources.update(ZOOM/name for name in ('gates.py','evaluation_z.py','method.py','populations.py'))
    for m in tuple(sys.modules.values()):
        path=getattr(m,'__file__',None)
        if (isinstance(path,str) and path.endswith('.py') and Path(path).is_absolute() and
                Path(path).resolve().is_relative_to(OUT.parent) and Path(path).is_file()):
            sources.add(Path(path).resolve())
    from t2_surface import inventory as callable_inventory
    coverage = {('os.path' if module is os.path else module.__name__): names
                for module, names in callable_inventory().items()}
    obj=dict(guarded_callables=coverage,prereg=sha(CODE/'T2-prereg.md'),versions={p:version(p) for p in PACKAGES},
             pins={str(p):sha(p) for p in sorted(sources)})
    path=AMENDMENT/'registration.json'
    signed(path,obj)
    stamp=CODE/'T2-registration.sha256'
    line=f'{sha(path)}  {path.relative_to(CODE)}\n'
    try:
        with stamp.open('x') as stream:
            stream.write(line)
    except FileExistsError:
        check(stamp.read_text()==line,'Installed registration differs')
    return obj

def dry():
    reg=registration()
    archive,batches,report=calculate()
    for name,obj in [('archive',archive),('batches',batches),('census',report)]:
        check(verified(ROOT/(name+'.json'))==obj,'Dry run disagrees with frozen '+name)
    return signed(AMENDMENT/'dry-run.json',dict(study='T2',classification=LABEL,test_reused=True,registration=reg,**report))

def launch(cards):
    import runtime_z
    import t2_locks as locks
    from holder_z import released
    runtime()
    hw=hardware()
    with hw.controller():
        locks.reclaim(hw)
        reg=registration()
        if not (ROOT/'commit.json').exists():
            check(not locks.v5_active(),'V5 controller active')
            check(dry()['registration']==reg,'Preflight drift')
            plan,req,pairs,archive,batches=prepared()
            from ledger import pin_frames
            pin_frames(ROOT,plan)
            reader(R8).verify_solver()
            reader(Z)
            hw=hardware()
            signed(ROOT/'run.json',dict(registration=reg))
            with locks.reserve(cards,ART):
                jobs={a:pending(ROOT,a,batches[a],plan,req,reg) for a in ARMS}
                if any(jobs.values()):
                    try:
                        with released(hw,requested=cards) as admitted:
                            check(admitted & cards,'No admitted GPU')
                            for arm,groups in jobs.items():
                                hw.launch_workers(arm,'reader',groups,admitted & cards)
                    finally:
                        locks.reclaim(hw)
                rows=collect(ROOT,plan,req,pairs,archive,batches,reg)
                commit_predictions(plan,rows,reg)
        subprocess.run([sys.executable,'-B',str(CODE/'t2_score.py')],check=True)

def cards_from(text):
    values=list(map(int,text.split(',')))
    check(len(values)==len(set(values)) and values and set(values)<={0,1,2,3},'Invalid physical cards')
    return set(values)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    for name in ('dry-run','register','launch'):
        mode.add_argument('--'+name,action='store_true')
    p.add_argument('--cards',default='0,1,2,3')
    args=p.parse_args()
    cards=cards_from(args.cards)
    install('runner' if args.launch else 'build' if args.register else 'dry')
    check(sys.executable=='/home/ccchu/miniconda3/envs/video-raft/bin/python','Use the frozen reader interpreter')
    if args.launch:
        launch(cards)
    elif args.register:
        print('T2 registration',key(register()))
    else:
        print(json.dumps(dry(),indent=2))

if __name__=='__main__':
    main()
