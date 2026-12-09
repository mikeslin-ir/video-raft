"""Run from the registered reader environment. --launch is required for execution."""
import argparse
from contextlib import nullcontext,contextmanager,ExitStack
import fcntl
import json
import os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
from context_z import ART, HERE, OUT, RULES, check, sha, verified
from gates import authorize

def v5_active():
    root = OUT/'grpo_v5_20261204'
    for p in Path('/proc').glob('[0-9]*'):
        try:
            cmd = (p/'cmdline').read_bytes().split(b'\0')
            args = [os.fsdecode(a) for a in cmd if a]
            if any(str(root)+'/' in a for a in args if a.endswith(('.py','.sh'))) or (
                (p/'cwd').resolve()==root and any(a.endswith(('.py','.sh')) for a in args)):
                return True
        except (OSError,RuntimeError):
            continue
    return False

TRAIN = ('m2train','m2smoke')

def card_set(stage,argument=None):
    default = '2,3' if stage in TRAIN else '0,1' if stage in ('smoke','fit','open') else '0,1,2,3'
    values = list(map(int,(argument or default).split(',')))
    cards = set(values)
    check(len(values)==len(cards) and cards and cards<={0,1,2,3},'Invalid physical GPU list')
    if stage in TRAIN:
        check(len(cards)==2,'M2T training requires two physical GPUs')
    if stage=='smoke':
        check(cards=={0,1},'Zoom smoke exercises physical cards 0 and 1')
    return cards

@contextmanager
def lane(hw,stage,root=ART):
    hw.ART = root/'m2-controller' if stage in TRAIN else root
    try:
        with hw.controller():
            hw.ART = root
            yield
    finally:
        hw.ART = root

@contextmanager
def reserve(cards,root=ART):
    directory = root/'gpu-locks'
    directory.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        for card in sorted(cards):
            f = stack.enter_context((directory/str(card)).open('a+'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','fit','fitrule','opendecide',*TRAIN,'m2open',*RULES['order']])
    parser.add_argument('--cards',help='Comma-separated physical card numbers')
    mode = parser.add_mutually_exclusive_group()
    for flag in ('--launch','--dry-run'):
        mode.add_argument(flag,action='store_true')
    args = parser.parse_args()
    from gates import install_guard
    install_guard()
    from ledger import verify
    verify(args.stage, data=False)
    requested = set() if args.stage in ('fitrule','opendecide') else card_set(args.stage,args.cards)
    if not args.launch:
        from budget import budget
        print(json.dumps(dict(budget(args.stage),cards=sorted(requested)),indent=2))
        return
    stage = args.stage
    from runtime_z import hardware
    hw = hardware()
    with lane(hw,stage):
        admission = authorize(stage)
        if stage in ('test','lvbench'):
            root = ART/stage
            check(not (root/'label-read.json').exists() or (root/'outcomes.json').exists(),
                  stage+' label read was interrupted after reservation')
        verify(stage,data=True)
        if stage=='fitrule':
            from evaluation_z import fitrule
            report = fitrule()
        elif stage=='opendecide':
            from evaluation_z import decide_open
            report = decide_open(admission)
        elif stage=='open' and (ART/'open/zoom-complete.json').is_file():
            report = verified(ART/'open/zoom-complete.json')
        elif stage in ('held','test','lvbench') and (ART/stage/'decision.json').is_file():
            report = verified(ART/stage/'decision.json')
        elif stage=='smoke' and (ART/'smoke/report.json').exists():
            report = verified(ART/'smoke/report.json')
        elif stage=='fit' and (ART/stage/'reads.json').is_file():
            report = {'questions':len(verified(ART/stage/'reads.json')),**verified(ART/stage/'costs.json')}
        else:
            check(not v5_active(),'The v5 controller or worker is still running')
            from evaluation_z import run
            from holder_z import released
            with reserve(requested), (released(hw,requested=requested) if requested & {2,3}
                                      else nullcontext(requested)) as admitted:
                cards = requested & admitted
                if stage in TRAIN:
                    from m2_train import run as train
                    check(cards==requested,'Both DDP cards must be available')
                    report = train(stage,cards)
                else:
                    report = run(stage,cards)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
