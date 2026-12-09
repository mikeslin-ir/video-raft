"""Use verified archive, timing and local receipts before scheduling a forward."""
from collections import defaultdict
from pathlib import Path
from stage import (ART, ARMS, DENSITY, check_open, module_at, object_hash, read, require, sha, shifts)
import records

density_dispatch = module_at(DENSITY/'dispatch.py')
queue, claim = density_dispatch.queue, density_dispatch.claim
verified, recovered = density_dispatch.verified, density_dispatch.recovered

def frozen():
    path = ART/'freeze.json'
    require((ART/'freeze.json.sha256').read_text()==sha(path)+'  freeze.json\n','Freeze checksum')
    packet = read(path)
    for name,digest in packet['launch_files'].items():
        require(sha(Path(name))==digest,'Frozen input changed '+name)
    return object_hash(packet)

def inputs():
    plan,requests = (read(ART/f) for f in ('manifest.json','requests.json'))
    check_open(plan['questions'])
    require(plan['questions'].keys()==requests.keys(),'Request population')
    return plan,requests

def population(plan,stage):
    require(stage in ('timing','stage1'),'Unknown stage')
    uids = list(plan['questions'])
    if stage=='timing':
        # Four open rows with fresh NEW pairs in both shapes.
        return [u for u in uids if plan['questions'][u]['views']['NEW-mixed']['clips'] not in
                [plan['questions'][u]['views'][a]['clips'] for a in ('R2-mixed','G2-mixed')]][:4]
    return uids

def jobs_for(run,stage,identity,plan,requests,refs,*,timing=None):
    jobs = []
    for u in population(plan,stage):
        q = plan['questions'][u]
        for k in shifts(len(q['row']['options'])):
            groups = defaultdict(list)
            for arm in ARMS:
                cell = requests[u][arm][str(k)]
                groups[cell['hash']].append(arm)
            for digest,arms in groups.items():
                missing = []
                existing = None
                ref = refs[u][str(k)].get(digest)
                if ref:
                    existing = ('density_screen/screen/'+ref['arm']+'/'+ref['receipt_sha256'],ref['aligned'])
                for arm in arms:
                    if records.path(run,arm,u,k).exists():
                        receipt = verified(run,identity,u,k,arm,plan,requests)
                        if existing:
                            require(receipt['aligned']==existing[1],'Conflicting identical receipts')
                        existing = arm,receipt['aligned']
                    else:
                        missing.append(arm)
                    if existing is None and timing and records.path(timing,arm,u,k).exists():
                        receipt = verified(timing,identity,u,k,arm,plan,requests)
                        existing = 'timing/'+arm+'/'+object_hash(receipt),receipt['aligned']
                if not missing:
                    continue
                cell = requests[u][arms[0]][str(k)]
                if existing:
                    for arm in missing:
                        recovered(run,identity,u,k,arm,existing[0],cell,q['views'][arm],existing[1])
                else:
                    jobs.append(dict(uid=u,k=k,arms=missing,cost=700+cell['tokens']))
    return jobs
