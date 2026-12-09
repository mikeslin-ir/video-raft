"""Explicitly admitted GPU chain. CPU report/acceptance are separate entry points."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from paths import *
from admission_gate import CARDS, pair, reserve, device_env, require_worker

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--stage',choices=('chain','analysis'),default='chain')
    p.add_argument('--gpus',choices=('0,1',))
    p.add_argument('--part',choices=('both','cg','lv'),default='both')
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument('--scoring-mode', choices=('one_pass','two_pass','letter_only'))
    scoring.add_argument('--letter-only', dest='scoring_mode', action='store_const', const='letter_only')
    scoring.add_argument('--no-letter-only', dest='scoring_mode', action='store_const', const='two_pass')
    p.set_defaults(scoring_mode=read(CODE/'config.json')['scoring_mode'])
    p.add_argument('--lv-e-free',action='store_true')
    p.add_argument('--siglip-cells',action='store_true')
    p.add_argument('--base-solver',action='store_true')
    return p.parse_args()

def dispatch_worker():
    runtime(cpu=False)
    i = require_worker()
    from render import Cell,Renderer
    from run_cells import Engine,run_cell
    job,slot,plan,mode = json.loads(sys.argv[2])
    if job=='features':
        from lv_siglip import extract
        extract(slot)
        return
    assert job in ('lv','cg') and all(c['bench']==job for c in plan)
    renderer = Renderer(job)
    model = None
    def load(name):
        nonlocal model
        if model is None:
            model = Engine(name,mode)
        return model
    for cfg in plan:
        run_cell(ART/'runs',Cell(**cfg),renderer,load,mode)

def main():
    a = arguments()
    cards = pair(a.gpus) if a.stage=='chain' else ()
    runtime()
    from dataclasses import asdict
    from analysis import report
    from candidates import prepare
    from render import cells,lv_db
    from budget import estimate
    from run_cells import folder,signature
    plan = cells(a.part,a.siglip_cells,a.base_solver,a.lv_e_free)
    with output(ART/'chain.lock').open('a+') as leader:
        fcntl.flock(leader,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.part!='cg':
            prepare()
        estimate(plan)
        if cards:
            jobs = []
            if a.part!='cg':
                shards = []
                for j in range(2):
                    from lv_siglip import completed
                    if not completed(j):
                        shards.append(j)
                if shards:
                    jobs.append(('features',[(j,[]) for j in shards]))
            for bench in ('lv','cg'):
                for model in ('nb-s42','base'):
                    group = []
                    for c in plan:
                        if (c.bench,c.model)!=(bench,model):
                            continue
                        out = folder(ART/'runs',a.scoring_mode,c)
                        if (out/'complete.json').exists():
                            receipt = read(out/'complete.json')
                            identity = read(out/'identity.json')
                            assert receipt['predictions']==sha(out/'predictions.jsonl') and receipt['identity']==sha(out/'identity.json')
                            assert identity==dict(cell=asdict(c),scoring_mode=a.scoring_mode,fixture=False,
                                                  signature=signature(bench,False),count=922 if bench=='cg' else 1549)
                            continue
                        group.append(asdict(c))
                    if group:
                        jobs.append((bench,[(j,group[j::2]) for j in range(2) if group[j::2]]))
            if jobs:
                stack,fds = reserve(cards)
                with stack,ThreadPoolExecutor(2) as threads:
                    for kind,work in jobs:
                        futures = []
                        for j,group in work:
                            i = cards[j]
                            env = os.environ.copy()
                            env.update(device_env(i,CARDS[i]),BUDGET_PAIR=a.gpus,BUDGET_LEADER=str(leader.fileno()),
                                       BUDGET_FDS=','.join(map(str,fds[i])))
                            py = CPU if kind=='features' else VLLM
                            command = [py,'-Bu',str(CODE/'launch.py'),'_worker',json.dumps([kind,j,group,a.scoring_mode])]
                            futures.append(threads.submit(subprocess.run,command,env=env,pass_fds=(leader.fileno(),*fds[i]),check=True))
                        for f in futures:
                            f.result()
        dest = report(ART/'runs',plan,a.scoring_mode)
        with atomic(ART/'REPORT.md') as p:
            p.write_bytes(dest.read_bytes())

if __name__=='__main__':
    if sys.argv[1:2]==['_worker']:
        dispatch_worker()
    else:
        main()
