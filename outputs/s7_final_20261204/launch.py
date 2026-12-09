"""Build and inspect on CPU by default. Only --launch can enter GPU admission."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from contextlib import ExitStack
import signal
import sqlite3
from s7 import *
from s7_features import picks,shard,local_db,ro
from s7_plan import accounting,prepare_stage
from s7_state import frozen,gate,jobs,signed,stage_inputs,dispatch_allowed
from s7_encoders import BATCH, WIDTH
from encoder_probe import PROBE, probe, validated_probe
from hardware import controller,released,launch_workers
from contextlib import closing

def summary(stage):
    root = ART/stage
    provisional = stage=='lvbench' and not (root/'prepared.json').exists()
    prefix = 'baseline-' if provisional else ''
    req = read(root/(prefix+'requests.json'))
    refs = read(root/(prefix+'archives.json'))
    counts = accounting(req,refs)
    mixed = counts['R2-mixed']['new']+counts.get('S1-mixed',{}).get('new',0)
    total = sum(v['new'] for v in counts.values())
    seconds = mixed*RULES['mixed_seconds']+counts['R8']['new']*RULES['r8_seconds']
    r = dict(questions=len(req),by_arm=counts,new_forwards=total,reader_gpu_h=round(seconds/3600,4),
             feature_gpu_h=0.)
    if stage=='lvbench':
        r['feature_gpu_h'] = round(sum(read(ART/'features/inventory.json')['estimated_feature_gpu_h'].values()),4)
        if provisional:
            # Four rotations of each LV question. R2 and R8 are already fingerprinted.
            n = sum(len(c['R2-mixed']) for c in req.values())
            use_density()
            from stage0_vendor.rotation import shifted
            from stage0_vendor.options import shifts
            from stage0_vendor.utils.prompting import simple_question_header
            headers = sorted(simple_question_header(shifted(dict(row,answer=min(row['options'])),k))
                             for row in population(stage).values() for k in shifts(len(row['options'])))
            # Distinct, prefix-free question/option headers force distinct full prompts
            # within S1, independent of the clips that will follow those headers.
            check(len(headers)==n and all(not b.startswith(a) for a,b in zip(headers,headers[1:])),
                  'LVBench rotated headers do not prove distinct requests')
            r['by_arm']['S1-mixed'] = dict(logical=n,distinct=n,new_range=[0,n])
            r.update(new_forwards=[total,total+n],reader_gpu_h=[round(seconds/3600,4),round((seconds+2.1*n)/3600,4)])
    return r

def feature_batches(name,identity):
    work = read(ART/'features'/(name+'-todo.json'))
    have = set()
    for part in range(4):
        path = local_db(name,part)
        if path.exists():
            # Recover any SQLite hot journal after a worker interruption.
            with closing(sqlite3.connect(path)) as db:
                if not db.execute("select name from sqlite_master where type='table'").fetchall():
                    continue
                check(db.execute('select freeze from metadata').fetchall()==[(identity,)],'Stale feature cache')
                have.update(db.execute('select role,text from vectors'))
    items = sorted(work,key=lambda v:len(v[1]))
    batches = [items[i:i+BATCH] for i in range(0,len(items),BATCH)]
    return [batch for batch in batches if any(tuple(v) not in have for v in batch)]


def validate_features(identity):
    import numpy as np
    files = {}
    counts = {}
    for name,width in WIDTH.items():
        expected = set(map(tuple,read(ART/'features'/(name+'-todo.json'))))
        counts[name] = len(expected)
        for part in range(4):
            path = local_db(name,part)
            with closing(ro(path)) as db:
                check(db.execute('select freeze from metadata').fetchall()==[(identity,)],'Stale feature cache')
                for role,text,blob in db.execute('select role,text,vec from vectors'):
                    item = role,text
                    check(item in expected and shard(*item)==part,'Unexpected encoder output')
                    expected.remove(item)
                    v = np.frombuffer(blob,'<f2').astype(np.float32)
                    check(v.shape==(width,) and abs(np.linalg.norm(v)-1)<0.001,'Invalid normalized encoder output')
            files[str(path)] = sha(path)
        check(not expected,'Incomplete encoder: '+name)
    receipt = ART/'features/validated.json'
    signed(receipt,dict(freeze=identity,probe=validated_probe(identity),counts=counts,files=files))
    return sha(receipt)


def prepare_lv(identity,admit):
    stage = 'lvbench'
    gate(ART,stage,identity)
    probe(identity)
    dispatch_allowed('features',identity)
    root = ART/stage
    if (root/'prepared.json').exists():
        validate_features(identity)
        stage_inputs(stage,identity)
        return
    for name in ('siglip','qwen'):
        work = feature_batches(name,identity)
        if work:
            launch_workers(stage,name,work,admit())
        check(not feature_batches(name,identity),'Incomplete encoder: '+name)
    validation = validate_features(identity)
    rows,ranks,clips = sources(stage)
    check(key([rows,ranks,clips])==read(ART/'freeze.json')['lvbench_input_hash'],'Changed LVBench inputs')
    selected = picks(stage,rows,ranks,clips)
    commit(root/'picks.json',selected)
    prepare_stage(stage,rows,ranks,clips,selected)
    files = [root/n for n in ('manifest.json','requests.json','archives.json','picks.json')]
    signed(root/'prepared.json',dict(freeze=identity,validation=validation,files={str(p):sha(p) for p in files}))

def run(stage,identity,admit):
    from analyze import analyze
    gate(ART,stage,identity)
    dispatch_allowed(stage,identity)
    if stage=='lvbench':
        validate_features(identity)
    plan,req,refs = stage_inputs(stage,identity)
    root = ART/stage
    if (root/'decision.json').exists():
        return analyze(stage)
    check(stage!='sealed' or not (root/'sealed-read.json').exists(),'A sealed read was consumed without a published decision')
    todo = jobs(root,identity,plan,req,refs)
    if todo:
        launch_workers(stage,'reader',todo,admit())
    check(not jobs(root,identity,plan,req,refs),'Incomplete reader queue')
    return analyze(stage)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['features',*STAGES,'all'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--launch',action='store_true')
    args = parser.parse_args()
    with controller():
        identity = frozen()
        if not args.launch:
            stages = STAGES if args.stage in ('all','features') else (args.stage,)
            result = {s:summary(s) for s in stages}
            lv_status = 'requires validated features'
            if (ART/'lvbench/prepared.json').exists():
                dispatch_allowed('lvbench',identity)
                lv_status = 'ready after CG gates'
            report = dict(freeze=identity,sealed='ready',test='requires sealed PASS',
                          lvbench=lv_status, encoder_parity='passed' if PROBE.exists() and validated_probe(identity)
                          else 'pending', splits=result)
            print(json.dumps(report,indent=2))
            if args.stage=='all' and not (ART/'dry-run-fix2.json').exists():
                commit(ART/'dry-run-fix2.json',report)
            if args.stage=='features':
                print(json.dumps(read(ART/'features/inventory.json'),indent=2))
            return
        if args.stage in STAGES:
            gate(ART,args.stage,identity)
        if args.stage=='features':
            gate(ART,'lvbench',identity)
        elif args.stage in STAGES:
            dispatch_allowed(args.stage,identity)
        frozen(full=True)
        with ExitStack() as stack:
            cards = None
            def admit():
                nonlocal cards
                if cards is None:
                    cards = stack.enter_context(released())
                return cards
            if args.stage=='features':
                prepare_lv(identity,admit)
            else:
                for stage in (STAGES if args.stage=='all' else [args.stage]):
                    if args.stage=='all' and stage=='lvbench' and not (ART/stage/'prepared.json').exists():
                        print('Stopped before LVBench. Run features --launch, then lvbench --launch.',flush=True)
                        break
                    result = run(stage,identity,admit)
                    print(json.dumps(result,indent=2),flush=True)
                    if result['decision']=='STOP':
                        break

if __name__=='__main__':
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    main()
