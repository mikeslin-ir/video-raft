"""Replay two real requests through the production reader and its OOM handler."""
import math
import numpy as np
from context_z import ART, check, key, signed, verified

# Empirical BF16 batch-shape tolerance, measured on fit questions.
MAX_LOGP_DIFF = 0.5
PARITY_CRITERIA = {
    'batch': {'max_abs_aligned_logp_diff': MAX_LOGP_DIFF, 'identical_argmax': True},
    'fallback': {'max_abs_aligned_logp_diff': 0.0},
}

def choose_pair(plan,req,arm='R8'):
    jobs = []
    for u,q in plan['questions'].items():
        cells = req[u][arm]
        k = next(int(k) for k in cells if int(k)>0)
        jobs.append([u,arm,k,cells[str(k)]['tokens']])
    pairs = [(a,b) for a in jobs for b in jobs if a[3]<b[3]<=1.125*a[3]]
    check(pairs,'No unequal-length pair fits the production batcher')
    return min(pairs,key=lambda pair:(pair[1][3],pair[0][3]))

def probe_identity(digest,req,group):
    return dict(adapter_digest=digest,requests=[
        dict(uid=u,arm=a,shift=int(k),cell_sha256=key(req[u][a][str(k)]))
        for u,a,k,n in sorted(group)])

def probe_digest(stage,reader):
    if stage.startswith('m2smoke/'):
        return reader.reader_id()
    from m2_adapter import files
    from m2_data import NB
    return key(files(NB))

def verify_parity(result,identity):
    check(all(result.get(k)==v for k,v in identity.items()),'Parity adapter or request identity mismatch')
    rows = result.get('measurements')
    requests = result.get('requests')
    check(result.get('criteria')==PARITY_CRITERIA and isinstance(rows,list) and
          isinstance(requests,list) and len(rows)==len(requests)==2, 'Missing parity evidence')
    for request,row in zip(requests,rows,strict=True):
        check(row['request']==request, 'Parity measurement request mismatch')
        winners = row['argmax']
        check(type(row['option_count']) is int and row['option_count']>=2 and
              set(winners)=={'singleton','batch','fallback'} and
              all(type(i) is int and 0<=i<row['option_count'] for i in winners.values()) and
              len(set(winners.values()))==1, f'Aligned parity argmax mismatch: {row}')
        diffs = row['max_abs_logp_diff']
        check(set(diffs)=={'batch','fallback'} and all(
              type(d) in (int,float) and math.isfinite(d) and 0<=d<=PARITY_CRITERIA[m]['max_abs_aligned_logp_diff']
              for m,d in diffs.items()), f'Aligned parity difference failed: {row}')
    return result

def reusable_result(path,identity):
    if not path.exists():
        return None
    result = verified(path)
    # Bad checksums or different requests/adapters remain provenance errors.
    check(all(result.get(k)==v for k,v in identity.items()),'Parity adapter or request identity mismatch')
    try:
        return verify_parity(result,identity)
    except (ValueError,KeyError,TypeError):
        return None

def worker(stage):
    import torch
    from unittest.mock import patch
    from runtime_z import setup
    from hf import align
    r = setup(stage)
    process = r.processor_job(stage)
    root = ART/stage
    req,plan = (verified(root/name) for name in ('requests.json','plan.json'))
    collate = r.collate
    def run(group):
        identity = probe_identity(probe_digest(stage,r),req,group)
        path = root/'result.json'
        cached = reusable_result(path,identity)
        if cached is not None:
            return cached
        check(len(group)==2 and group[0][3]!=group[1][3] and len(r.length_batches(group))==1,
              'Probe needs an unequal-length production batch')
        group = r.length_batches(group)[0]
        option_counts = {r.cache_key(req[u][a][str(k)],k):len(plan['questions'][u]['row']['options'])
                         for u,a,k,_ in group}
        # Bypass receipt lookup/publication only inside this diagnostic process.
        scores,work,shapes = {},{},{}
        for mode in ('singleton','batch','fallback'):
            values,records,calls = {},{},[]
            def capture(cell,k,displayed,source):
                ident = r.cache_key(cell,k)
                check(ident not in values,'Duplicate probe forward')
                r.scores_ok(displayed,option_counts[ident])
                values[ident] = np.array(align(displayed,k))
                records[ident] = source['worker_seconds']
            def observed(encoded,pad_id):
                batch = collate(encoded,pad_id)
                lengths = [v['input_ids'].shape[1] for v in encoded]
                calls.append(lengths)
                if len(encoded)==2:
                    for i,n in enumerate(lengths):
                        pad = max(lengths)-n
                        check(torch.equal(batch['input_ids'][i,pad:],encoded[i]['input_ids'][0]) and
                              torch.all(batch['attention_mask'][i,:pad]==0) and
                              torch.all(batch['input_ids'][i,:pad]==pad_id),'Probe left padding drift')
                    for field in ('image_grid_thw','pixel_values'):
                        check(torch.equal(batch[field],torch.cat([v[field] for v in encoded])),
                              'Probe concatenation drift '+field)
                    if mode=='fallback':
                        raise torch.cuda.OutOfMemoryError('Smoke forced OOM after production collation')
                return batch
            with patch.object(r,'cached',return_value=None),patch.object(r,'store_score',capture),patch.object(r,'collate',observed):
                for batch in ([[j] for j in group] if mode=='singleton' else [group]):
                    process(batch)
            expected = {'batch':[2],'singleton':[1,1],'fallback':[2,1,1]}[mode]
            check(list(map(len,calls))==expected,'Probe did not execute '+mode)
            check(len(values)==2,'Missing probe scores')
            scores[mode],work[mode],shapes[mode] = values,records,calls
        rows = []
        for request,(u,a,k,_) in zip(identity['requests'],sorted(group),strict=True):
            h = r.cache_key(req[u][a][str(k)],k)
            single = scores['singleton'][h]
            rows.append(dict(request=request,option_count=len(single),
                             argmax={m:int(np.argmax(v[h])) for m,v in scores.items()},
                             max_abs_logp_diff={m:float(np.abs(scores[m][h]-single).max())
                                                for m in ('batch','fallback')}))
        tokens = sum(plan['questions'][u]['views'][a]['visual_tokens'] for u,a,k,n in group)
        physical = {mode:dict(fresh_forwards=len(v),visual_tokens=tokens,worker_seconds=sum(v.values()))
                    for mode,v in work.items()}
        result = dict(criteria=PARITY_CRITERIA,measurements=rows,lengths=shapes,physical=physical,**identity)
        if path.exists():
            # Retain the complete earlier proof before replacing its canonical path.
            from v5_common import replace_json
            old = verified(path)
            signed(root/('superseded-'+key(old)+'.json'),old)
            replace_json(path,dict(payload=result,sha256=key(result)))
        else:
            signed(path,result)
        return verify_parity(result,identity)
    return run

def probe(plan,req,cards,stage='smoke/parity',arm='R8'):
    from runtime_z import hardware,setup
    from ledger import pin_frames
    root = ART/stage
    group = choose_pair(plan,req,arm)
    identity = probe_identity(probe_digest(stage,setup(stage)),req,group)
    if reusable_result(root/'result.json',identity) is None:
        questions = {u:plan['questions'][u] for u,a,k,n in group}
        clips = {c:plan['clips'][c] for q in questions.values() for c in q['views'][arm]['clips']}
        subplan = dict(questions=questions,clips=clips)
        pin_frames(root,subplan)
        signed(root/'plan.json',subplan)
        signed(root/'requests.json',{u:req[u] for u in questions})
        hardware().launch_workers(stage,'reader',[group],{min(cards)})
    return verify_parity(verified(root/'result.json'),identity)
