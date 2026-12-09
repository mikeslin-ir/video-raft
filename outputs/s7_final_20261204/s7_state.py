"""Freeze, dispatch gates and resumable per-fingerprint receipts."""
from s7 import *
import math

PARENT = '9dcff20eaeb0c793db8b8e76173f65d32f041fc1ebf82ca808d31f677ee4e30c'
FIX1 = 'caff4191c1c51cc4b6b69d7b6677265aea3574b0097ad99f2ef470dc3b66c544'
AMENDMENT = 'freeze-fix2.json'


def lv_input():
    # Freeze the exact word strings, retrieval order, captions and frame paths
    # that feed the derived LV matrix and requests before any outcomes.
    rows,ranks,clips=sources('lvbench')
    return [rows,ranks,clips]

def frozen(full=False):
    base = ART/'freeze.json'
    check(sha(base)==read(ART/'freeze.sha256.json')==PARENT, 'Wrong S7 parent freeze')
    previous = ART/'freeze-fix1.json'
    check(sha(previous)==read(ART/'freeze-fix1.sha256.json')==FIX1,'Wrong fix1 amendment')
    fix1 = read(previous)
    check(fix1['parent_sha256']==PARENT,'Fix1 parent')
    amendment = ART/AMENDMENT
    identity = sha(amendment)
    check(identity==read(ART/'freeze-fix2.sha256.json'), 'Amendment checksum')
    changes = read(amendment)
    check(changes['parent_sha256']==FIX1, 'Amendment parent')
    freeze = read(base)
    pins = {**freeze['files'], **fix1['files'], **changes['files']}
    for name,h in pins.items():
        if full or name.endswith('.py'):
            check(sha(Path(name))==h,'Frozen dependency changed: '+name)
    if full:
        for name,h in freeze['solver'].items():
            check(sha(Path(name))==h,'Frozen solver changed: '+name)
        check(key(lv_input())==freeze['lvbench_input_hash'],'LVBench inputs changed')
    return identity


def dispatch_allowed(stage,identity):
    check(sha(ART/AMENDMENT)==identity, 'Dispatch freeze mismatch')
    check(stage in (*STAGES, 'features'), 'Unknown dispatch')
    if stage in ('sealed','test'):
        return
    from encoder_probe import validated_probe
    probe = validated_probe(identity)
    if stage=='lvbench':
        path = ART/'features/validated.json'
        prepared = ART/'lvbench/prepared.json'
        check(path.is_file() and prepared.is_file(), 'LVBench requires validated features; run features --launch')
        validated = load_signed(path)
        plan = load_signed(prepared)
        check(validated['freeze']==plan['freeze']==identity and validated['probe']==probe and
              plan['validation']==sha(path), 'Stale LVBench validation')


def signed(path,value):
    return commit(path,dict(payload=value,sha256=key(value)))

def load_signed(path):
    p = read(path)
    check(key(p['payload'])==p['sha256'],'Checksum mismatch: '+str(path))
    return p['payload']

def gate(root,stage,identity):
    check(stage in STAGES,'Unknown evaluation stage')
    for prev in STAGES[:STAGES.index(stage)]:
        path = root/prev/'decision.json'
        check(path.exists(),f'{stage} requires {prev}/decision.json')
        d = load_signed(path)
        check(d['freeze']==identity and d['stage']==prev and
              (d['decision']=='PASS' if prev=='sealed' else d['decision'] in ('CLAIM_PASS','CLAIM_FAIL')),
              f'{stage} blocked by {prev} decision')

def stage_inputs(stage,identity):
    gate(ART,stage,identity)
    dispatch_allowed(stage,identity)
    root = ART/stage
    if stage=='lvbench':
        binding = load_signed(root/'prepared.json')
        check(binding['freeze']==identity,'Stale LVBench plan')
        pins = binding['files']
        check(sha(root/'picks.json')==pins[str(root/'picks.json')], 'LVBench picks drift')
    else:
        pins = read(ART/'freeze.json')['files']
    result = []
    for name in ('manifest','requests','archives'):
        p = root/(name+'.json')
        check(sha(p)==pins[str(p)],'Input drift: '+str(p))
        result.append(read(p))
    plan,req,_ = result
    ids = sorted(plan['questions'])
    check(key(ids)==read(ART/'freeze.json')['uid_hashes'][stage] and set(ids)==req.keys(),'UID binding')
    use_density()
    from shared import shifts
    for u,q in plan['questions'].items():
        ks = {str(k) for k in shifts(len(q['row']['options']))}
        check(set(req[u])==set(ARMS) and all(set(cells)==ks for cells in req[u].values()),'Incomplete requests')
    return result

def put_score(root,identity,cell,displayed,source):
    h = cell['hash']
    return signed(root/'scores'/h[:2]/(h+'.json'),dict(freeze=identity,cell=cell,displayed=displayed,source=source))

def score(root,identity,cell,n):
    h = cell['hash']
    p = root/'scores'/h[:2]/(h+'.json')
    if not p.exists():
        return None
    r = load_signed(p)
    v = r['displayed']
    check(r['freeze']==identity and r['cell']==cell and len(v)==n and all(map(math.isfinite,v)) and
          abs(sum(map(math.exp,v))-1)<1e-4,'Stale or invalid distribution: '+h)
    return v

def jobs(root,identity,plan,req,refs):
    from s7_plan import OLD
    use_density()
    import records
    old_id = key(read(OLD/'freeze.json')) if refs else None
    seen = {}
    todo = []
    for u,cells in req.items():
        n = len(plan['questions'][u]['row']['options'])
        for a,ks in cells.items():
            for k,cell in ks.items():
                h = cell['hash']
                check(seen.get(h,cell)==cell,'Identical fingerprint with different token count')
                if h in seen:
                    continue
                seen[h] = cell
                if score(root,identity,cell,n) is not None:
                    continue
                if h in refs:
                    src,shift,digest = refs[h]
                    r = records.load(OLD/'study',old_id,'FULL',src,shift,n)
                    check(key(r)==digest and r['request_sha256']==h and r['tokens']==cell['tokens'],'Archive mismatch')
                    v = [r['aligned'][(i+shift)%n] for i in range(n)]
                    put_score(root,identity,cell,v,'stage0/FULL/'+digest)
                else:
                    todo.append([u,a,int(k),cell['tokens']])
    return sorted(todo,key=lambda t:-t[3])
