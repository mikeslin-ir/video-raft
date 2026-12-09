"""CPU dry run by default. Only --launch enters the GPU controller."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from p1_common import install,runtime_dirs,ROOT,CODE,STUDY,ART,SIZE,hardware,reader

def check_dry(identity):
    from context_z import check,verified,signed
    from p1_inventory import census
    from ledger import pin_frames
    for s in SIZE:
        dest=ROOT/'prepared'/s
        pin_frames(dest,verified(dest/'plan.json'))
    archive,batches,report=census()
    for name,current in [('archive',archive),('batches',batches),('census',report)]:
        check(verified(ROOT/(name+'.json'))==current,'Registered census drift '+name)
    return signed(ROOT/'dry-run.json',dict(registration=identity,**report))

def reclaim(hw):
    import fcntl
    import signal
    flags=hw.HOLD/'release'
    fd=os.open(flags,os.O_RDONLY|os.O_DIRECTORY)
    mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGTERM,signal.SIGINT})
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        for c in (2,3):
            owner,flag=flags/f'.{hw.CODE.name}-gpu{c}.owner',flags/str(c)
            if owner.exists():
                if flag.exists() and os.path.samestat(owner.lstat(),flag.lstat()):
                    flag.unlink()
                owner.unlink()
        os.fsync(fd)
    finally:
        os.close(fd)
        signal.pthread_sigmask(signal.SIG_SETMASK,mask)

def launch(identity,cards,locks):
    from context_z import check,verified,signed
    from holder_z import released
    from p1_reads import pending,stage_binding,complete,collect,commit
    from p1_registration import registration
    hw=hardware()
    with hw.controller():
        reclaim(hw)
        with locks.reserve(cards,ART):
            check(registration()[0]==identity and not locks.v5_active(),'Stale registration or active V5 controller')
            if not (ROOT/'commit.json').exists():
                expected=verified(ROOT/'dry-run.json')
                check(expected==check_dry(identity),'Launch preflight drift')
                r=reader()
                r.verify_solver()
                signed(ROOT/'run.json',dict(registration=identity))
                try:
                    with released(hw,requested=cards) as admitted:
                        check(admitted & cards,'No admitted cards')
                        by_split=verified(ROOT/'batches.json')
                        for split,groups in by_split.items():
                            base=ROOT/'prepared'/split
                            plan,req=(verified(base/n) for n in ('plan.json','requests.json'))
                            stage_binding(split,identity,req,groups,write=True)
                            missing=pending(r,split,req,plan,groups,identity)
                            hw.launch_workers('reads/'+split,'reader',missing,admitted & cards)
                            for g in groups:
                                complete(r,split,req,plan,g,identity)
                finally:
                    reclaim(hw)
                commit(collect(identity),identity)
            subprocess.run([sys.executable,'-B',str(CODE/'p1_score.py')],check=True)
            return verified(ROOT/'summary.json')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    for flag in ('launch','dry-run','register'):
        mode.add_argument('--'+flag,action='store_true')
    p.add_argument('--cards',default='0,1,2,3')
    args=p.parse_args()
    install('runner' if args.launch else 'build' if args.register else 'dry-run')
    from context_z import check,module_file
    runtime_dirs()
    import runtime_z
    from p1_registration import register,registration
    check(sys.executable=='/home/ccchu/miniconda3/envs/video-raft/bin/python','Use the registered interpreter')
    if args.register:
        register()
        print(registration()[0])
        return
    identity,_=registration()
    if args.launch:
        locks=module_file('p1_card_locks',STUDY/'launch.py')
        result=launch(identity,locks.card_set('held',args.cards),locks)
    else:
        result=check_dry(identity)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()
