"""Account once per reader/request/shift and publish immutable batch and prediction receipts."""
from collections import Counter
from pathlib import Path
from math import isfinite
from t2_common import (ARMS, ART, C2, CACHES, CODE, P, PHASES, R8, READERS, ROOT, S, TEST,
                       Z, ZA, cache_id, check, combine, distribution, key, read, score_path,
                       sha, shifts, signed, verified)

def inventory(plan,req,pairs,limit):
    from reader_v5 import length_batches
    prior=verified(TEST/'predictions.json')
    timing={a:verified(TEST/s/'reader-time.json') for a,s in ((C2,'followup'),(Z,'trained'))}
    archive,batches,stats,seen={}, {},{},set()
    check(len(req)==922 and req.keys()==plan['questions'].keys()==pairs.keys()==prior.keys(),'Population mismatch')
    for a in ARMS:
        counts=Counter()
        jobs=[]
        max_tokens=0
        visual=0
        for u in sorted(req):
            q=plan['questions'][u]
            n=len(q['row']['options'])
            ks=shifts(n)
            cells=req[u][a]
            check(set(req[u])==set(ARMS) and set(cells)==set(map(str,ks)),'Incomplete question/arm')
            view=q['views'][a]
            if a not in (R8,C2):
                check(view['visual_tokens']<=q['views'][R8]['visual_tokens'],'Hybrid exceeds R8 budget')
            if a==P and pairs[u]['pairs'][a]==pairs[u]['pairs'][ZA]:
                check(view==q['views'][ZA] and cells==req[u][ZA],'P1a alias drift')
            visual+=4*(view['visual_tokens']+(q['views'][R8]['visual_tokens'] if a==Z else 0))
            values=[]
            for k in ks:
                cell=cells[str(k)]
                ident=cache_id(a,cell,k)
                tokens=cell['tokens']
                counts['logical']+=1
                counts['truncations']+=int(tokens>limit)
                max_tokens=max(max_tokens,tokens)
                if ident not in seen:
                    for root in CACHES:
                        path=score_path(root,ident)
                        if path.is_file():
                            distribution(path,a,cell,k,n)
                            archive[ident]=dict(path=str(path),sha256=sha(path))
                            break
                if ident in archive:
                    counts['archive']+=1
                    if a in PHASES and pairs[u]['old_shifts']==ks:
                        values.append(verified(Path(archive[ident]['path']))['displayed'])
                elif ident in seen:
                    counts['alias']+=1
                else:
                    counts['fresh']+=1
                    jobs.append([u,a,k,tokens])
                seen.add(ident)
            if a in PHASES and pairs[u]['old_shifts']==ks:
                check(len(values)==4,'Missing A3 equal-schedule receipts')
                aligned=combine(values,ks)
                check(aligned.index(max(aligned))==prior[u][a],'A3 prediction parity '+u)
                counts['a3_predictions_verified']+=1
        batches[a]=length_batches(jobs)
        ref=timing[C2 if a==C2 else Z]
        rate=ref['worker_seconds']/ref['new']
        stats[a]=dict(logical=counts['logical'],fresh=counts['fresh'],archive=counts['archive'],
                      in_run_alias=counts['alias'],truncations=counts['truncations'],max_tokens=max_tokens,
                      a3_predictions_verified=counts['a3_predictions_verified'],batches=len(batches[a]),
                      mean_visual_tokens_per_question=visual/len(req),gpu_hours=counts['fresh']*rate/3600)
    report=dict(logical_including_shared_r8_pass_for_zoom=4*len(req)*(len(ARMS)+1),questions=len(req),videos=len({q['row']['video_id'] for q in plan['questions'].values()}),
                logical=sum(v['logical'] for v in stats.values()),unique_requests=len(seen),
                fresh=sum(v['fresh'] for v in stats.values()),archived_unique=len(archive),context_limit=limit,
                max_tokens=max(v['max_tokens'] for v in stats.values()),arms=stats,
                truncations=sum(v['truncations'] for v in stats.values()),gpu_hours=sum(v['gpu_hours'] for v in stats.values()),
                historical_seconds_per_hybrid=timing[Z]['worker_seconds']/timing[Z]['new'],
                p1a_resolved=sum(p['anchor'] is not None for p in pairs.values()),
                p1a_changed=sum(p['pairs'][P]!=p['pairs'][ZA] for p in pairs.values()),
                zoom_changed=sum(p['pairs'][Z]!=p['old_z'] for p in pairs.values()),
                a3_longer_schedule=sum(len(p['old_shifts'])>4 for p in pairs.values()))
    check(report['logical']==22128 and report['truncations']==0 and report['fresh']+len(archive)==len(seen),
          'Invalid T2 census')
    return archive,batches,report

def bundle_path(root,arm,group):
    return root/arm/'batches'/(key(group)+'.json')

def publish(root,arm,group,packet,plan,req,reg,repair=True):
    from reader_v5 import scores_ok
    check(packet['registration']==reg and packet['reader']==READERS[arm] and packet['group']==group and
          packet['mode'] in ('batch','oom-single') and len(packet['displayed'])==len(group) and
          isfinite(packet['seconds']) and packet['seconds']>=0,'Batch receipt mismatch')
    source=dict(registration=reg,batch=key(group),bundle=key(packet),stage=arm,mode=packet['mode'],
                worker_seconds=packet['seconds']/len(group))
    for (u,a,k,t),v in zip(group,packet['displayed'],strict=True):
        cell=req[u][a][str(k)]
        check(a==arm and t==cell['tokens'],'Wrong batch member')
        scores_ok(v,len(plan['questions'][u]['row']['options']))
        path=score_path(root,cache_id(a,cell,k))
        rec=dict(reader=READERS[a],cell=cell,shift=k,displayed=v,source=source)
        if path.exists():
            check(verified(path)==rec,'Published rotation disagrees with batch')
        else:
            check(repair,'Missing durable rotation receipt')
            signed(path,rec)

def pending(root,arm,groups,plan,req,reg,repair=True):
    missing=[]
    for group in groups:
        path=bundle_path(root,arm,group)
        if path.is_file():
            publish(root,arm,group,verified(path),plan,req,reg,repair)
        else:
            check(all(not score_path(root,cache_id(a,req[u][a][str(k)],k)).exists() for u,a,k,t in group),
                  'Orphan rotation receipt')
            missing.append(group)
    return missing

def collect(root,plan,req,pairs,archive,batches,reg):
    rows={}
    for a in ARMS:
        check(not pending(root,a,batches[a],plan,req,reg,repair=False),'Incomplete batches '+a)
    for u,q in plan['questions'].items():
        n=len(q['row']['options'])
        ks=shifts(n)
        pred,resources,proofs={}, {},{}
        for a in ARMS:
            values=[]
            proofs[a]=[]
            for k in ks:
                cell=req[u][a][str(k)]
                ident=cache_id(a,cell,k)
                path=score_path(root,ident)
                if ident in archive:
                    ref=archive[ident]
                    path=Path(ref['path'])
                    check(any(path==score_path(p,ident) for p in CACHES) and sha(path)==ref['sha256'],
                          'Archive bytes changed '+ident)
                rec=distribution(path,a,cell,k,n)
                proofs[a].append(key(rec))
                values.append(rec['displayed'])
            aligned=combine(values,ks)
            pred[a]=aligned.index(max(aligned))
            resources[a]=4*(q['views'][a]['visual_tokens']+(q['views'][R8]['visual_tokens'] if a==Z else 0))
        rows[u]=dict(video=q['row']['video_id'],public_row_sha256=key(q['row']),predictions=pred,
                     visual_tokens=resources,receipts=proofs,trigger=pairs[u]['anchor'] is not None,
                     changed=pairs[u]['pairs'][P]!=pairs[u]['pairs'][ZA])
    return rows

def binding(plan,rows,reg):
    check(len(rows)==922 and rows.keys()==plan['questions'].keys(),'Incomplete prediction population')
    preds={}
    for u,row in rows.items():
        q=plan['questions'][u]['row']
        p=preds[u]=row['predictions']
        check(row['public_row_sha256']==key(q) and row['video']==q['video_id'] and set(p)==set(ARMS) and
              all(type(i) is int and 0<=i<len(q['options']) for i in p.values()) and
              all(len(row['receipts'][a])==4 for a in ARMS),'Invalid prediction binding '+u)
        if not row['changed']:
            check(row['receipts'][P]==row['receipts'][ZA] and p[P]==p[ZA],'Unchanged P1a diverged')
        check(row['trigger'] or not row['changed'],'Unresolved anchor changed pair')
    return preds,dict(registration=reg,plan=key(plan),rows=key(rows),predictions=key(preds))

def verify_commit(plan,rows,predictions,packet,reg):
    expected_preds,expected_packet=binding(plan,rows,reg)
    check(expected_packet==packet and expected_preds==predictions,'T2 prediction commitment mismatch')

def commit_predictions(plan,rows,reg):
    preds,packet=binding(plan,rows,reg)
    signed(ROOT/'blind-questions.json',rows)
    signed(ROOT/'predictions.json',preds)
    signed(ROOT/'commit.json',packet)

def prepared():
    return [verified(ROOT/(name+'.json')) for name in ('plan','requests','pairs','archive','batches')]
