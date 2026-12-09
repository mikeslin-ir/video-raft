"""Schedule only frozen screen requests. Identical hashes at a shift share a forward."""
import sqlite3
from collections import defaultdict
from shared import *
from density import ARMS
import records

def frozen():
    receipt = read(ART/'freeze.json')
    for name,value in receipt['files'].items():
        require(sha(Path(name))==value, f'Frozen dependency changed: {name}')
    return object_hash(receipt)

def inputs():
    plan, requests = (read(ART/f) for f in ('manifest.json','requests.json'))
    split = read(ART/'split.json')
    videos = set(split['screen']['videos'])
    questions = plan['questions']
    require(len(questions)==231 and questions.keys()==requests.keys() and
            all(u==q['row']['uid'] and q['row']['video_id'] in videos for u,q in questions.items()),
            'Screen identity check failed')
    return plan,requests

def population(plan,stage):
    require(stage in ('timing','screen'),'Unknown stage')
    uids = list(plan['questions'])
    return uids[:32] if stage=='timing' else uids

def verified(run,identity,u,k,arm,plan,requests):
    item = plan['questions'][u]
    rec = records.load(run,identity,arm,u,k,len(item['row']['options']))
    expected = requests[u][arm][str(k)]
    require(rec['request_sha256']==expected['hash'] and rec['tokens']==expected['tokens'] and
            rec['visual_tokens']==item['views'][arm]['visual_tokens'], f'Bad request receipt {u}/{arm}/{k}')
    return rec

def recovered(run,identity,u,k,arm,src,cell,view,aligned):
    records.store(run,dict(uid=u,k=k,arm=arm,freeze=identity,request_sha256=cell['hash'],
                           aligned=aligned,tokens=cell['tokens'],visual_tokens=view['visual_tokens'],
                           counts=view['counts'],reused=src))

def jobs_for(run,stage,identity,plan,requests,refs):
    reruns = {(r['uid'],r['k']) for r in refs['rerun']}
    jobs = []
    for u in population(plan,stage):
        item = plan['questions'][u]
        for k in shifts(len(item['row']['options'])):
            groups = defaultdict(list)
            for arm in ARMS:
                cell = requests[u][arm][str(k)]
                groups[cell['hash']].append(arm)
            for arms in groups.values():
                existing = None
                missing = []
                for arm in arms:
                    cell = requests[u][arm][str(k)]
                    if records.path(run,arm,u,k).exists():
                        r = verified(run,identity,u,k,arm,plan,requests)
                        existing = arm,r['aligned']
                    elif arm=='R8' and (u,k) not in reruns:
                        r = refs['matched'][u][str(k)]
                        require(r['request_sha256']==cell['hash'], 'Cached FULL mismatch')
                        existing = 'stage0v3/FULL/'+r['receipt_sha256'],r['aligned']
                        missing.append(arm)
                    else:
                        missing.append(arm)
                if existing:
                    for arm in missing:
                        recovered(run,identity,u,k,arm,existing[0],cell,item['views'][arm],existing[1])
                elif missing:
                    jobs.append(dict(uid=u,k=k,arms=missing,cost=700+cell['tokens']))
    return jobs

def queue(run,stage,jobs):
    # LPT preferred row shards; workers steal the next available request when their shard empties.
    costs = defaultdict(int)
    for job in jobs:
        costs[job['uid']] += job['cost']
    loads, cards = {2:0,3:0},{}
    for u in sorted(costs,key=lambda u:(-costs[u],u)):
        cards[u] = min(loads,key=loads.get)
        loads[cards[u]] += costs[u]
    import json
    with sqlite3.connect(run/(stage+'-queue.db')) as db:
        db.execute('DROP TABLE IF EXISTS jobs')
        db.execute('CREATE TABLE jobs(id INTEGER PRIMARY KEY,uid TEXT,k INTEGER,arms TEXT,cost INTEGER,card INTEGER,taken INTEGER DEFAULT 0)')
        db.executemany('INSERT INTO jobs(uid,k,arms,cost,card) VALUES(?,?,?,?,?)',
                       ((j['uid'],j['k'],json.dumps(j['arms']),j['cost'],cards[j['uid']]) for j in jobs))
    return loads

def claim(db,card):
    db.execute('BEGIN IMMEDIATE')
    job = db.execute('SELECT id,uid,k,arms FROM jobs WHERE taken=0 ORDER BY (card=?) DESC,cost DESC,id LIMIT 1',(card,)).fetchone()
    if job:
        db.execute('UPDATE jobs SET taken=? WHERE id=?',(card,job[0]))
    db.commit()
    return job
