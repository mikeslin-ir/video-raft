"""CPU preflight by default. Explicit --launch runs the preregistered A5 study."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
import signal
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True

from a5_common import (ART,HERE,NEW,ROOT,SIZE,blind_rows,check,hardware,key,
                       module_file,registration,signed,verified)
from a5_plan import prepare
from a5_reads import acquire,arm_plan,census
from a5_score import commit,derive,score

def preflight(identity,cards):
    blind = blind_rows()
    plan,req,shifts,limit = prepare(blind)
    arms = census(plan,req,shifts,limit,blind)
    report = dict(study='A5',registration=identity,cards=sorted(cards),questions=SIZE,arms=arms,
                  logical=sum(c['logical'] for c in arms.values()),fresh=sum(c['fresh'] for c in arms.values()),
                  truncated=sum(c['truncated'] for c in arms.values()),gpu_hours=sum(c['gpu_hours'] for c in arms.values()))
    if report['truncated']:
        raise SystemExit(json.dumps(report,indent=2))
    return report,(blind,plan,req,shifts)

def collect(cards,identity,inputs):
    blind,plan,req,shifts = inputs
    reads = {}
    for arm in NEW:
        reads[arm] = acquire(arm,arm_plan(plan,arm),{u:{arm:v[arm]} for u,v in req.items()},shifts,cards,identity)
    rows = {}
    for u,b in blind.items():
        scores = dict(b['reads'])
        resources = dict(b['resources'])
        for arm in NEW:
            scores[arm],resources[arm] = reads[arm][u]
        row = derive(b,scores,resources)
        check(all(row['predictions'][a]==b['predictions'][a] for a in b['reads']), 'A4 comparator drift')
        row['dense_clips'] = {a:plan['questions'][u]['views'][a]['clips'][-2:] for a in NEW[:2]}
        rows[u] = row
    return rows

def reclaim_holder_flags(hw):
    """Recover the holder's hard-link ownership records under its directory lock."""
    flags = hw.HOLD/'release'
    fd = os.open(flags, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            for card in (2, 3):
                owner = flags/f'.{hw.CODE.name}-gpu{card}.owner'
                try:
                    owned = owner.lstat()
                except FileNotFoundError:
                    continue
                flag = flags/str(card)
                try:
                    if os.path.samestat(owned, flag.lstat()):
                        flag.unlink()
                except FileNotFoundError:
                    pass
                owner.unlink()
            os.fsync(fd)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    finally:
        os.close(fd)

def launch(a1, cards):
    from holder_z import released
    from v5_common import s7_freeze
    hw = hardware()
    with hw.controller():
        reclaim_holder_flags(hw)
        with a1.reserve(cards, ART):
            identity = registration()
            check(not a1.v5_active(), 'V5 controller active')
            if not (ROOT/'commit.json').exists():
                _, inputs = preflight(identity, cards)
                signed(ROOT/'run.json', dict(registration=identity, index=key(verified(ROOT/'prepared/index.json'))))
                with released(hw, requested=cards) if cards & {2,3} else nullcontext(cards) as admitted:
                    rows = collect(cards & admitted, identity, inputs)
                commit(ROOT, rows, identity, key(sorted(inputs[0])))
            return score(ROOT, identity, s7_freeze()['uid_hashes']['lvbench'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--launch',action='store_true')
    parser.add_argument('--cards',default='0,1,2,3')
    args = parser.parse_args()
    check(sys.executable=='/home/ccchu/miniconda3/envs/video-raft/bin/python','Use the registered interpreter')
    a1 = module_file('a5_locks',HERE/'launch.py')
    cards = a1.card_set('lvbench',args.cards)
    if not args.launch:
        report,_ = preflight(registration(),cards)
        from v5_common import replace_json
        replace_json(ROOT/'dry-run.json',report)
    else:
        try:
            report = launch(a1, cards)
        except BlockingIOError:
            parser.exit(2,'Requested physical card or A5 controller is busy.\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
