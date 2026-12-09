"""CPU controller. Launch requires an explicit CLI flag. Only physical 2/3."""
import argparse
from collections import defaultdict
from contextlib import ExitStack,suppress
import fcntl
import json
import signal
import subprocess
import time
from paths_b import *
from shared import cpu_only
from pilot_hardware import release
from dispatch import queue, verified, recovered
import records

def supervise(stage,cards):
    run=ART/stage
    run.mkdir(exist_ok=True,parents=True)
    processes=[]
    with release(tuple(cards)),ExitStack() as stack:
        try:
            for card in cards:
                log=stack.enter_context((run/f'gpu{card}.log').open('a',buffering=1))
                processes.append(subprocess.Popen([CPU,'-Bu',CODE/'worker_b.py',stage,str(card)],
                    cwd=run,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),CUBLAS_WORKSPACE_CONFIG=':4096:8'),
                    start_new_session=True,stdout=log,stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):
                    break
                time.sleep(1)
            require(all(p.poll()==0 for p in processes),'Worker failed; see '+str(run))
        finally:
            for p in processes:
                if p.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(p.pid,signal.SIGTERM)
            for p in processes:
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(p.pid,signal.SIGKILL)
                    p.wait()

def jobs(stage,run,identity,plan,cells):
    from reader_plan import archive_ref,request_key
    jobs=[]
    counts=defaultdict(int)
    groups=defaultdict(list)
    for u,arms in cells.items():
        for a,row in arms.items():
            digest=object_hash(plan['questions'][u]['views'][a])
            for k,c in row.items():
                groups[request_key(stage,k,c,digest)].append([u,a,int(k)])
    for group in groups.values():
        u,a,k=group[0]
        v=plan['questions'][u]['views'][a]
        cell=cells[u][a][str(k)]
        existing=None
        missing=[]
        for owner,name,shift in group:
            if records.path(run,name,owner,shift).exists():
                rec=verified(run,identity,owner,shift,name,plan,cells)
                if existing:
                    require(existing[1]['aligned']==rec['aligned'],'Conflicting duplicate receipts')
                existing=(str(records.path(run,name,owner,shift)),rec)
                counts['complete']+=1
            else:
                missing.append([owner,name,shift])
        if not missing:
            continue
        if not existing and stage in ('open','g8'):
            existing=archive_ref(u,a,k,plan,cell)
        if existing:
            src,rec=existing
            for owner,name,shift in missing:
                recovered(run,identity,owner,shift,name,src+'/'+object_hash(rec),cell,v,rec['aligned'])
            counts['recovered']+=len(missing)
        else:
            jobs.append(dict(uid=missing[0][0],k=k,arms=missing,cost=700+cell['tokens']))
            counts['shared']+=len(missing)-1
    counts['remaining_forwards']=len(jobs)
    return jobs,dict(counts)

def score(stage,plan,menu_path=None):
    from reader_plan import requests_for
    from readout import collect,report
    run=ART/stage
    locked_json(run/'manifest.json',plan)
    if stage=='g8':
        cells=read(run/'requests.json')
    else:
        cells=requests_for(stage,plan) if plan['questions'] else {}
        locked_json(run/'requests.json',cells)
    packet=dict(stage=stage,density='control' if stage=='g8' else 'mixed',registration=sha(ART/'freeze.json'),
                files={str(p):sha(p) for p in [run/'manifest.json',run/'requests.json',*([menu_path] if menu_path else [])]})
    locked_json(run/'freeze.json',packet)
    identity=object_hash(packet)
    todo,counts=jobs(stage,run,identity,plan,cells)
    print(stage,counts,flush=True)
    loads=queue(run,stage,todo)
    save(run/'schedule.json',dict(counts=counts,shard_loads=loads))
    if todo:
        supervise(stage,(2,3))
    scores=collect(run,plan,cells,identity,stage)
    if stage in ('open','g8'):
        report(stage,scores,plan)
    return scores

def run(stage):
    from reader_plan import open_plan,train_plan
    from train_b import frozen_picks
    if stage=='features':
        supervise('regions',(2,3))
        from regions import freeze_features
        freeze_features()
    elif stage=='s2':
        supervise('s2',(2,))
    elif stage=='open':
        score('open',open_plan(frozen_picks()),ART/'s2/picks-freeze.json')
        score('g8',open_plan())
    elif stage=='s3':
        from signal_b import prepare_signal,contrasts,signal_metrics
        menus=prepare_signal()
        train=read(ART/'train.json')
        scores=score('signal',train_plan(menus),ART/'signal/policy.json')
        audit=contrasts(scores,train)
        path=ART/'audit/preselection.json'
        locked_json(path,dict(main=sha(ART/'signal/freeze.json'),choices=audit))
        sub={u:{a:menus[u][a] for a in c['arms']} for u,c in audit.items()}
        extra=score('audit',train_plan(sub),path)
        m=signal_metrics(scores,audit,extra)
        m['policy']=sha(ART/'signal/policy.json')
        m['audit_preselection']=sha(path)
        m['new_reader_gpu_seconds']=sum(s['forward_seconds'] for dataset in (scores,extra) for row in dataset.values() for s in row.values())
        locked_json(ART/'signal/results.json',m)
        atomic(ART/'signal/REPORT.md',f"# S3 signal check\n\n{m['decision']}. Fixed advantage scale {m['s']} nat.\n\n"+
               '\n'.join(f"- {k}: {v}" for k,v in m['counts'].items())+'\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('features','s2','open','s3'))
    p.add_argument('--launch',action='store_true')
    args=p.parse_args()
    cpu_only()
    if not args.launch:
        print(f'./cpu.sh launch.py {args.stage} --launch')
        return
    require(os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Wrong PCI ordering')
    def stop(sig,_frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    with (ART/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_registration()
        for var in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH'):
            folder=ART/'runtime'/var.lower()
            folder.mkdir(exist_ok=True,parents=True)
            os.environ[var]=str(folder)
        run(args.stage)

if __name__=='__main__':
    from access_b import install
    install()
    # BEGIN S4-S6 registered extension
    if any(arg in ('s4','s5','control','s6') for arg in sys.argv[1:]):
        from online.pipeline import main as online_main
        online_main()
        sys.exit(0)
    if '--help' in sys.argv or '-h' in sys.argv:
        print('Registered online stages: s4, s5, control, s6. Use STAGE --help for options.')
    # END S4-S6 registered extension
    main()
