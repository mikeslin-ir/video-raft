"""CPU stage controller. A block commit is the only optimizer resume boundary."""
import argparse
import fcntl
import json
import os
import signal
from paths_b import ART, atomic, locked_json, read, require, sha
from shared import cpu_only
from online.evaluate import require_s4, stage4, stage6
from online.fit import block_root, committed, finish, source
from online.freeze import LEDGER,verify
from online.hardware import check_release_flags
from online.reader import acquisition
from online.worker import launch_workers

def dry(stage):
    parent = read(ART/'freeze.json')
    from online.freeze import PARENT
    require(sha(ART/'freeze.json') == PARENT and
            sha(ART/'allocation.json') == parent['files'][str(ART/'allocation.json')], 'Allocation drift')
    blocks = read(ART/'allocation.json')['blocks']
    if stage not in ('s4','s5'):
        print({'control':'Replay exactly the completed S4+S5 acquisitions (S4 only after STOP), 0 reader calls.',
               's6':'After PASS: final GRPO and supervised, then winning ranking at k4 and matched R4; maximum 7 cumulative open arms. After STOP: descriptive S4-only control.'}[stage])
        return
    s3 = read(ART/'signal/schedule.json')['counts']
    frac = s3['shared']/(s3['remaining_forwards']+s3['shared'])
    print('Block  questions  fresh draws  probes  shift calls  est new  est reused  est GPU-h')
    print('Forecast from S3 shared shifts. Exact counts follow snapshot T, draws, swaps and archive matching.')
    total = new_total = reused_total = 0
    for i,b in enumerate(blocks,1):
        if (i<=6)!=(stage=='s4'):
            continue
        draws = len(b['uids'])*4
        probes = len(b['probes'])
        raw = (draws+2*probes)*2
        schedule = block_root(i)/'acquired.json'
        if schedule.exists():
            # One timed receipt per actual reader forward, aliases have zero time.
            from online.reader import packet_inputs
            from dispatch import verified
            from paths_b import object_hash
            run = block_root(i)/'reader'
            ident = object_hash(packet_inputs(run))
            plan,cells = [read(run/f) for f in ('manifest.json','requests.json')]
            new = sum('seconds' in verified(run,ident,u,int(k),a,plan,cells)
                      for u,arms in cells.items() for a,ks in arms.items() for k in ks)
            reused = raw-new
        else:
            reused = round(raw*frac)
            new = raw-reused
        print(f'{i:5} {len(b["uids"]):10} {draws:12} {probes:7} {raw:12} {new:8} {reused:11} {new*2.1/3600:10.3f}')
        total += raw
        new_total += new
        reused_total += reused
    limit = 6912 if stage=='s4' else 22152
    require(total==limit,'Registered call budget drift')
    print(f'Training ceiling {total:,} forwards ({total*2.1/3600:.3f} GPU-h). '
          f'Forecast {new_total:,} new + {reused_total:,} reused, {new_total*2.1/3600:.3f} reader GPU-h.')
    if stage=='s4':
        print('Separate open read 3/7 after block 6: 231 questions, 1,044 shifts before reuse, <=0.609 reader GPU-h.')
    else:
        print('No S5 open reads.')

def training(stage):
    control = stage=='control'
    if stage=='s4':
        indices = range(1,7)
    else:
        dec = require_s4(passed=stage=='s5')
        last = 26 if dec['decision']=='PASS' else 6
        indices = range(1 if control else 7,last+1)
        if control:
            committed(last,False)
    blocks = read(ART/'allocation.json')['blocks']
    for i in indices:
        root = block_root(i,control)
        if i>1:
            committed(i-1,control)
        if not ((root/'complete.json').exists() or (root/'state.pt').exists()):
            if control:
                committed(i,False)
            else:
                if not (root/'policy.json').exists():
                    launch_workers('snapshot',root,i)
                policy = read(root/'policy.json')
                require(policy['parent']==sha(source(i,False)) and policy['amendment']==sha(LEDGER)
                        and policy['block']==i,'Stale acquisition snapshot')
                acquisition(root,blocks[i-1])
            launch_workers('update',root,i,control)
        metrics = finish(i,control)['metrics']
        if not control:
            summary = {k:v for k,v in metrics.items() if k not in ('kl_by_step','diversity')}
            print(f'{stage.upper()} block {i:02d}',json.dumps(summary),flush=True)
    if stage=='s4':
        stage4()
    else:
        root = ART/stage
        seconds = [committed(i,control)['metrics']['wall_seconds'] for i in indices]
        scope = ('S4 only' if last==6 else 'S4+S5') if control else 'remaining S5 blocks'
        accounting = [read(block_root(i)/'acquired.json')['accounting'] for i in indices]
        reader_seconds = 0 if control else sum(b['reader_gpu_seconds'] for b in accounting)
        locked_json(root/'endpoint.json',dict(block_acquisitions=accounting,reader_gpu_seconds=reader_seconds,scope=scope,last_block=last,state=committed(last,control)['state'],
                    amendment=sha(LEDGER),selector_update_wall_seconds=seconds))
        atomic(root/'REPORT.md',f'# {stage.upper()} training\n\nCompleted {scope}. Final block {last}. '
               f'Selector updates used {sum(seconds):.1f} wall seconds on GPUs 2+3. '
               f'Reader forwards used {reader_seconds:.1f} GPU-seconds.\n')

def main():
    cpu_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('s4','s5','control','s6'))
    parser.add_argument('--launch',action='store_true')
    args = parser.parse_args()
    if not args.launch:
        dry(args.stage)
        return
    require(os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Wrong PCI ordering')
    def stop(sig,frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    with (ART/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='s5':
            require_s4(passed=True)
        verify()
        check_release_flags()
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        for var in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH'):
            folder = ART/'runtime'/var.lower()
            folder.mkdir(exist_ok=True,parents=True)
            os.environ[var]=str(folder)
        if args.stage=='s6':
            stage6()
        else:
            training(args.stage)
