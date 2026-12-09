import os
import sys
import sqlite3
from contextlib import closing
from p1_common import install,runtime_dirs,hardware,reader,ROOT,STUDY,SIZE
if __name__=='__main__':
    install('worker')
from context_z import check,key,module_file,verified
runtime_dirs()
from p1_registration import registration
from p1_reads import stage_binding,forward

def run(stage,task,card):
    check(stage in ('reads/'+s for s in SIZE) and task=='reader' and not (ROOT/'commit.json').exists(),
          'Invalid P1 worker')
    split=stage.split('/')[1]
    identity,_=registration()
    check(verified(ROOT/'run.json')==dict(registration=identity),'Unregistered launcher')
    hw=hardware()
    hw.guard(card)
    r=reader()
    base=ROOT/'prepared'/split
    plan,req=(verified(base/n) for n in ('plan.json','requests.json'))
    groups=verified(ROOT/'batches.json')[split]
    stage_binding(split,identity,req,groups)
    ids={key(g) for g in groups}
    sys.path.insert(0,str(STUDY/'a5'))
    from a5_reads import forward_batch
    load=module_file('p1_a5_model',STUDY/'a5/worker.py').load_model
    runtime_dirs()
    proc,model=r.processor(),load(r)
    def process(group):
        check(key(group) in ids,'Unregistered job')
        forward(r,split,plan,req,group,proc,model,'cuda:0',identity,forward_batch)
    drain=module_file('p1_parent_worker',STUDY/'worker.py').drain
    with closing(sqlite3.connect(ROOT/stage/'reader-queue.sqlite',timeout=120)) as db:
        drain(db,card,process,lambda:hw.clear(card,os.getpid()))

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
