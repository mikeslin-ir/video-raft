"""Pooled validation checkpoint selection and one frozen CG test decision."""
import hashlib
import json
import os
import numpy as np
import torch

from policy_v5 import aligned_scores, reward
from training_v5 import curves, restore, setup
from v5_common import (HERE, ROOT, SPLIT_HASH, validation_access, train_features, check, key, pinned_s7, s7, s7_freeze, sha,
                       signed, v4, verified)
from validation_v5 import population, plan_for, gold_index


def best_epoch(correct):
    check(len(correct)==3,'Missing validation epoch')
    return max(range(3), key=correct.__getitem__)


def checkpoint(epoch):
    return ROOT/'train'/f'epoch{epoch}.pt'


def receipt_path(epoch,name):
    return ROOT/'select'/f'epoch{epoch}'/name/'qa.json'


def registration():
    # The outcome ledger is appended after the signed, pre-outcome amendment.
    protocol = (HERE/'PROTOCOL.md').read_bytes().split(b'\n## Defect ledger',1)[0]
    digest = hashlib.sha256(protocol).hexdigest()
    check(digest=='383b3477fcddf78bf80f3d495d79204c3be7b1c0c0f485732e3921d659315293',
          'Registered protocol changed')
    return dict(train_split=SPLIT_HASH, amendment=digest, epochs=[0,1,2],
                population={name:key(rows) for name,rows in population().items()},
                rule='max_total_correct_earliest_tie')


def counts(flags,base):
    return dict(correct=sum(flags.values()),fixes=sum(v and not base[u] for u,v in flags.items()),
                breaks=sum(base[u] and not v for u,v in flags.items()))


def validation_receipt(epoch,name,rows,digest,base):
    target = receipt_path(epoch,name)
    r = verified(target)
    flags = r['flags']
    check(r['checkpoint']==digest and r['epoch']==epoch and r['split']==name and
          r['population']==key(rows) and r['questions']==len(rows) and flags.keys()==rows.keys() and
          all(type(v) is bool for v in flags.values()) and
          all(r[k]==v for k,v in counts(flags,flags if epoch==0 else base).items()),
          'Validation receipt mismatch '+str(target))
    for f in ('plan','requests'):
        check(r[f]==sha(target.with_name(f+'.json')), 'Validation reader binding '+str(target))
    return r


def collect_decision():
    check(verified(ROOT/'select'/'registration.json')==registration(),'Validation registration changed')
    groups = population()
    receipts, correct, checkpoints = [],[],[]
    base = {}
    for epoch in range(3):
        digest = sha(checkpoint(epoch))
        checkpoints.append(digest)
        bindings = {}
        total = 0
        for name,rows in groups.items():
            target = receipt_path(epoch,name)
            r = validation_receipt(epoch,name,rows,digest,base.get(name))
            if epoch==0:
                base[name] = r['flags']
            bindings[name] = sha(target)
            total += r['correct']
        receipts.append(bindings)
        correct.append(total)
    winner = best_epoch(correct)
    return dict(registration=registration(),epoch=winner,correct=correct,receipts=receipts,
                checkpoints=checkpoints,checkpoint_sha256=checkpoints[winner])


@validation_access()
def decision():
    path = ROOT/'selection.json'
    check(path.exists(), 'CG test requires the pooled validation selection decision')
    d = verified(path)
    check(d==collect_decision(), 'Frozen selection changed')
    return d


@validation_access()
@torch.no_grad()
def validate_epoch(epoch,cards):
    from reader_v5 import acquire
    registered = registration()
    check(epoch in registered['epochs'], 'Unregistered validation epoch')
    signed(ROOT/'select'/'registration.json',registered)
    model,_ = setup()
    fit = train_features()[1]
    path = checkpoint(epoch)
    state = restore(path,model)
    check(state['fit']==fit, 'Selection requires the 747-video fit')
    if epoch==0:
        check(all(torch.count_nonzero(p)==0 for p in model.pair[-1].parameters()), 'Epoch 0 residual drift')
    summary = dict(correct=0,fixes=0,breaks=0)
    reports = {}
    for name,rows in population().items():
        target = receipt_path(epoch,name)
        base = verified(receipt_path(0,name))['flags'] if epoch else None
        reused = target.exists()
        if reused:
            r = validation_receipt(epoch,name,rows,sha(path),base)
        else:
            plan,shifts = plan_for(name,epoch,model,cards)
            stage = str(target.parent.relative_to(ROOT))
            output = acquire(stage,plan,shifts,cards,validation=name)
            flags,predictions = {},{}
            for u in rows:
                gold = gold_index(name,u,plan['questions'][u]['row'])
                predictions[u] = reward(output[u]['v5'],shifts[u],gold)[1]
                flags[u] = predictions[u]==gold
            r = signed(target,dict(epoch=epoch,split=name,questions=len(rows),population=key(rows),
                       checkpoint=sha(path),plan=sha(target.with_name('plan.json')),
                       requests=sha(target.with_name('requests.json')),flags=flags,predictions=predictions,
                       **counts(flags,base if epoch else flags)))
        reports[name]=r
        for field in summary:
            summary[field]+=r[field]
        print('validation',epoch,name,'reused' if reused else 'scored',{k:r[k] for k in summary},flush=True)
    signed(epoch_report(epoch), dict(epoch=epoch, **summary, splits={
        name:{field:r[field] for field in summary} for name,r in reports.items()}))
    # On resume, keep every already-published epoch on the curves.
    reports = []
    for i in registered['epochs']:
        if not epoch_report(i).is_file():
            break
        reports.append(verified(epoch_report(i)))
    curves(ROOT/'train', reports)


def epoch_report(epoch):
    return ROOT/'select'/f'epoch{epoch}'/'report.json'


@validation_access()
def select(cards):
    if (ROOT/'selection.json').exists():
        return decision()
    epochs = registration()['epochs']
    check(all(checkpoint(e).with_suffix('.json').is_file() and checkpoint(e).is_file() for e in epochs),
          'Run training before pooled validation selection')
    for e in epochs:
        if not epoch_report(e).exists():
            validate_epoch(e,cards)
    results = [verified(epoch_report(e)) for e in epochs]
    previous_reward = None
    for epoch in (1,2):
        updates = [r for p in sorted((ROOT/'train').glob(f'e{epoch}-b*/updates.json')) for r in verified(p)]
        current = sum(r['draw_reward']*r['questions'] for r in updates)/sum(r['questions'] for r in updates)
        if previous_reward is None:
            initial = verified(ROOT/'train'/'e1-b00/updates.json')
            previous_reward = sum(r['draw_reward']*r['questions'] for r in initial)/sum(r['questions'] for r in initial)
        if current>previous_reward and results[epoch]['correct']<results[epoch-1]['correct']:
            for name in population():
                audit_held(epoch,[verified(receipt_path(i,name)) for i in epochs],current,previous_reward,name)
        previous_reward = current
    curves(ROOT/'train', results)
    signed(ROOT/'selection.json',collect_decision())
    return decision()


def audit_held(epoch, results, current, previous, name):
    from hf import align
    from reader_v5 import cached
    root = receipt_path(epoch,name).parent
    plan, req = verified(root/'plan.json'), verified(root/'requests.json')
    fixes, breaks = [], []
    for u,q in plan['questions'].items():
        opts = sorted(q['row']['options'])
        cells = req[u]['v5']
        aligned = [align(cached(cells[str(k)],k,len(opts)),k) for k in v4.shifts(len(opts))]
        pred = int(np.mean(aligned,axis=0).argmax())
        check(pred==results[epoch]['predictions'][u], 'Held alignment differs '+u)
        if results[epoch]['flags'][u] != results[epoch-1]['flags'][u]:
            (fixes if results[epoch]['flags'][u] else breaks).append(u)
    from training_v5 import event
    event(ROOT/'train',dict(action='verified_validation_rotations',split=name,epoch=epoch,draw_reward=current,
                             previous_reward=previous, fixes=fixes,breaks=breaks))


def test_plan(cards,d):
    check(d == decision(), "Test plan requires the frozen selection")
    from reader_v5 import make_requests
    from cg_features_v5 import TestBank, test_matrix
    from fit_clue import center
    model,_ = setup()
    state = restore(checkpoint(d['epoch']),model)
    rows,ranks,clips = s7.sources('test')
    check(key(sorted(rows))==s7_freeze()['uid_hashes']['test'],'CG test UID drift')
    plan, req = pinned_s7('manifest.json'), pinned_s7('requests.json')
    check(plan['questions'].keys()==req.keys()==rows.keys() and
          all(q['row']==rows[u] for u,q in plan['questions'].items()), 'S7 test row drift')
    fit=state['fit']
    if d['epoch']==0:
        check(all(torch.count_nonzero(p)==0 for p in model.pair[-1].parameters()), 'Epoch zero residual drift')
        rel,valid = test_matrix(rows,ranks)
        x = center(rel.astype(float),valid)[0]/fit['sd']
        prior = fit['slope']*x[:,:,0]+x[:,:,1:]@fit['weights']
        picks = {}
        for u, scores, live in zip(sorted(rows),prior,valid,strict=True):
            ranks_i,ranks_j = np.triu_indices(int(live.sum()),k=1)
            utilities = fit['a']*(scores[ranks_i]+scores[ranks_j])
            check(np.isfinite(utilities).all(), 'Non-finite test S1 utility')
            best = int(utilities.argmax())
            picks[u] = [int(ranks_i[best]),int(ranks_j[best])]
    else:
        bank = TestBank(rows,ranks,clips,fit,cards)
        picks = {}
        with torch.inference_mode():
            for u in rows:
                z,_,pairs = model(bank.features(u))
                picks[u]=pairs[z.argmax()].tolist()
    fresh = {}
    density = s7.use_density()
    for u, pair in picks.items():
        ids = [ranks[u][i]['clip_id'] for i in pair]
        q = plan['questions'][u]
        views = q['views']
        view = density.make_view(clips,ids,'mixed',views['R8']['visual_tokens'])
        match = next((a for a,v in views.items() if v==view),None)
        plan['clips'].update({c:clips[c] for c in ids})
        views['v5']=view
        if match:
            req[u]['v5']=req[u][match]
        else:
            fresh[u]=dict(row=q['row'],views=dict(v5=view))
    ks = {u:v4.shifts(len(r['options'])) for u,r in rows.items()}
    if fresh:
        new = make_requests(dict(questions=fresh,clips=plan['clips']),ks)
        for u,arms in new.items():
            req[u].update(arms)
    return plan,req,ks


def test_labels(plan):
    d = decision()
    check(len(plan['questions'])==922 and key(sorted(plan['questions']))==s7_freeze()['uid_hashes']['test'],
          'Invalid test population')
    root = ROOT/'test'
    pred = verified(root/'predictions.json')
    check(pred['selection']==key(d) and pred['predictions'].keys()==plan['questions'].keys(),
          'Test labels require frozen predictions')
    marker = root/'label-read.json'
    try:
        f = marker.open('x')
    except FileExistsError:
        raise ValueError('Test label read already reserved') from None
    with f:
        json.dump(dict(selection=key(d), predictions=key(pred)),f)
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    gold = {}
    with s7.qpath('test').open() as stream:
        for line in stream:
            row=json.loads(line)
            q=plan['questions'][row['uid']]['row']
            check(all(row[k]==q[k] for k in ('uid','video_id','question','options'))
                  and row['uid'] not in gold and row['answer'] in q['options'], 'Test answer join')
            gold[row['uid']]=row['answer']
    check(gold.keys()==plan['questions'].keys(),'Missing test labels')
    return gold


def test(cards):
    from reader_v5 import acquire
    # S7 analyze shares a filename with earlier stages. Import by path.
    comparison = v4.module_at(s7.CODE/'analyze.py').comparison
    d=decision()
    root=ROOT/'test'
    final=root/'results.json'
    if final.exists():
        result=verified(final)
        check(result['selection']==key(d),'Stale test result')
        return result
    check(not (root/'label-read.json').exists(),
          'Test label read already reserved without a committed result')
    arms=['v5','S1-mixed','R2-mixed','R8']
    pred_path=root/'predictions.json'
    if pred_path.exists():
        stored=verified(pred_path)
        check(stored['selection']==key(d),'Stale test predictions')
        ps=stored['predictions']
        plan=pinned_s7('manifest.json')
    else:
        plan,req,ks=test_plan(cards,d)
        output=acquire('test/reader',plan,ks,cards,test=True,known=req)
        ps={}
        for u,q in plan['questions'].items():
            opts=sorted(q['row']['options'])
            ps[u]={a:opts[int(aligned_scores(output[u][a],ks[u]).argmax())] for a in arms}
        signed(pred_path,dict(selection=key(d),predictions=ps))
    check(ps.keys()==plan['questions'].keys() and all(set(v)==set(arms) for v in ps.values()),
          'Incomplete frozen predictions')
    # Predictions and selection are immutable across retries, including a crash during analysis.
    gold=test_labels(plan)
    uids=sorted(gold)
    videos=[plan['questions'][u]['row']['video_id'] for u in uids]
    flags={a:np.array([ps[u][a]==gold[u] for u in uids],int) for a in arms}
    result=signed(final,dict(questions=len(uids),videos=len(set(videos)),selection=key(d),epoch=d['epoch'],
                  comparators={'S1-mixed':'historical full-fit S1-mixed'},
                  correct={a:int(v.sum()) for a,v in flags.items()},
                  comparisons={a:comparison(flags['v5']-flags[a],videos) for a in arms[1:]}))
    print(json.dumps(result,indent=2),flush=True)
    return result
