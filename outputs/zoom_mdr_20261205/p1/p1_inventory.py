"""Index actual development reader batches, then price the union of missing cells."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import math
import sqlite3
from p1_common import ART,A4,A5,A6,PROBES,ROOT,M2T,SIZE,ARMS,Z,S,B,N,A,receipts,shifts
from context_z import check,key,verified,signed,sha

def producers(split):
    if split=='lvbench':
        return [(A4,'reads/trained'),(A5,'s1/trained'),(A5,'zall/trained')]
    return [(ART,('m2open' if split=='open' else 'held')+'/trained'),(PROBES,split+'/m2t'),
            (A6,split+'/zall/trained')]

def compatible(group):
    lengths=[j[3] for j in group]
    return 1<=len(lengths)<=2 and min(lengths)>0 and max(lengths)<=1.125*min(lengths)

def sources(split,questions,wanted):
    """Only visit completed, concrete jobs from these dev producer stages."""
    by_id={}
    for root,stage in producers(split):
        folder=root/stage
        req=verified(folder/'requests.json')
        check(req.keys()==questions.keys(),'Archive split drift')
        if root in (A5,A6):
            packet=verified(folder/'batches.json')
            check(packet['reader']==M2T and packet['requests']==key(req),'Old batch binding')
            groups=packet['batches']
        else:
            uri=(folder/'reader-queue.sqlite').as_uri()+'?mode=ro&immutable=1'
            with closing(sqlite3.connect(uri,uri=True)) as db:
                groups=[json.loads(payload) for payload, in db.execute('select payload from jobs where done=1 order by id')]
        for g in groups:
            check(compatible(g),'Incompatible production batch')
            members=[]
            for u,a,k,t in g:
                cell=req[u][a][str(k)]
                check(cell['tokens']==t,'Batch token mismatch')
                ident=key([M2T,cell,k])
                path=root/'scores'/ident[:2]/(ident+'.json')
                members.append((ident,path,cell))
            if not any(ident in wanted and ident not in by_id for ident,_,_ in members):
                continue
            objects=[]
            for (u,a,k,_),(_,path,cell) in zip(g,members,strict=True):
                receipts.add(path)
                obj=verified(path)
                check((obj['reader'],obj['cell'],obj['shift'])==(M2T,cell,k),'Historical receipt drift')
                import reader_v5 as r
                r.scores_ok(obj['displayed'],len(questions[u]['row']['options']))
                objects.append(obj)
            if root in (A5,A6):
                marker=folder/'completed'/(key(g)+'.json')
                receipts.add(marker)
                check(verified(marker)==dict(registration=packet['registration'],batch=key(g),
                      receipts=[key(obj) for obj in objects]),'Historical batch completion drift')
            for job,(ident,path,_),obj in zip(g,members,objects,strict=True):
                src=obj['source']
                if ident not in wanted or ident in by_id or src.get('stage')!=stage:
                    continue
                seconds=src['worker_seconds']
                check(math.isfinite(seconds) and seconds>=0,'Invalid historical timing')
                # The production forward writes the same per-member elapsed time.
                # A resumed legacy queue or OOM can execute a singleton.
                actual=[j for j,other in zip(g,objects,strict=True) if other['source'].get('stage')==stage
                        and other['source'].get('worker_seconds')==seconds]
                check(job in actual and compatible(actual),'Incompatible historical forward')
                by_id[ident]=dict(path=str(path),sha256=sha(path),batch=actual,queued_batch=g,stage=stage)
    return by_id

def census():
    import runtime_z
    from p1_common import reader
    r=reader()
    by_split,archive,batches={}, {},{}
    seen=set()
    replay=verified(ROOT/'pair-reproduction.json')
    check(replay['model']==sha(ROOT/'model.json'),'Independent replay model drift')
    for split,count in SIZE.items():
        dest=ROOT/'prepared'/split
        plan=verified(dest/'plan.json')
        qs=plan['questions']
        req=verified(dest/'requests.json')
        ref_folder=A5/'prepared' if split=='lvbench' else A6/'prepared'/split
        zref=verified(ref_folder/'requests.json')
        sref=zref if split=='lvbench' else verified(producers(split)[0][0]/producers(split)[0][1]/'requests.json')
        for u,rq in req.items():
            for a,parent in ((Z,zref),(S,sref)):
                check(all(c==parent[u][a][k] for k,c in rq[a].items()),'Re-rendered control mismatch '+u)
        pairs=verified(dest/'pairs.json')
        check(replay['splits'][split]==dict(independent_pairs=count,pairs_sha256=sha(dest/'pairs.json'),
              plan_sha256=sha(dest/'plan.json')),'Independent replay plan drift')
        check(len(qs)==count and qs.keys()==req.keys()==pairs.keys(),'Incomplete dry run')
        timing=verified(producers(split)[-1][0]/producers(split)[-1][1]/'reader-time.json')
        rate=timing['worker_seconds']/timing['new']
        wanted={r.cache_key(c,int(k)) for arms in req.values() for cells in arms.values() for k,c in cells.items()}
        old=sources(split,qs,wanted)
        archive.update(old)
        stats={}
        jobs=[]
        for a in ARMS:
            hits=shared=fresh=peak=truncated=0
            for u in sorted(qs):
                n=len(qs[u]['row']['options'])
                cells=req[u][a]
                check(set(cells)==set(map(str,shifts(n))) and set(req[u])==set(ARMS),'Rotation drift')
                for k,c in cells.items():
                    ident=r.cache_key(c,int(k))
                    peak=max(peak,c['tokens'])
                    truncated+=c['tokens']>32768
                    if ident in old:
                        hits+=1
                    elif ident in seen:
                        shared+=1
                    else:
                        check(a not in (S,Z),'Missing historical control batch '+str((split,u,a,k,ident)))
                        fresh+=1
                        jobs.append([u,a,int(k),c['tokens']])
                    seen.add(ident)
            stats[a]=dict(logical=4*count,archived=hits,shared=shared,fresh=fresh,max_tokens=peak,
                          truncated=truncated,gpu_hours=fresh*rate/3600)
            check(not truncated,'Context overflow')
        batches[split]=r.length_batches(jobs)
        changed=lambda arm:sum(v['pairs'][arm]!=v['pairs'][Z] for v in pairs.values())
        by_split[split]=dict(questions=count,arms=stats,seconds_per_fresh_rotation=rate,
            timed_stems=sum(v['seconds'] is not None for v in pairs.values()),
            timestamp_triggers=sum(v['anchor'] is not None for v in pairs.values()),p1a_changed=changed(A),
            idea_d_changed=sum(v['idea_d']!=v['pairs'][Z] for v in pairs.values()),p1b_changed=changed(B),
            ablation_changed=changed(N),independent_pairs=count,batches=len(batches[split]))
    report=dict(label='exploratory dev',splits=by_split,unique_requests=len(seen),
                logical_requests=sum(SIZE.values())*len(ARMS)*4,
                compatible_archive_batches=len({key([v['path'].split('/scores/')[0],v['stage'],v['batch']]) for v in archive.values()}),
                unique_archived=len(archive),fresh=len(seen)-len(archive),limit=32768,
                max_tokens=max(row['max_tokens'] for s in by_split.values() for row in s['arms'].values()),
                truncated=0,gpu_hours=sum(row['gpu_hours'] for s in by_split.values() for row in s['arms'].values()))
    check(report['fresh']==sum(len(g) for groups in batches.values() for g in groups),'Union mismatch')
    return archive,batches,report
