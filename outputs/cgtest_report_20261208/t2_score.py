"""CPU-only replay of the reserved A3 outcome reader after complete T2 prediction commitment."""
from pathlib import PurePosixPath
from t2_common import (ARMS, ART, LABEL, M2T, P, R8, ROOT, S, TEST, Z, ZA, ZOOM,
                       _replay_names, check, key, require_scoring_scope, scoring_scope, signed, verified)

# V1's 12-07 opaque archive identity (device, inode, size, mtime_ns, ctime_ns).
A3_OUTCOME_STAT = (2065,156447086,15680,1796483783451078711,1796483783463078756)

class ReplaySourceName(PurePosixPath):
    """Lexical source identity for A3 guard setup in the raw-input-denying T2 scorer."""
    def resolve(self):
        return self

def a3_gold(plan):
    require_scoring_scope(plan)
    import s7
    # The completed reader needs only the registered spelling for its digest
    # lookup. A3 builds two path maps during setup. Give it lexical names for
    # those maps while T2 denies every raw lookup (including through aliases).
    raw = {stage:ReplaySourceName(s7.qpath(stage)) for stage in ('test','lvbench')}
    token = _replay_names.set(raw)
    try:
        import gates
        gates.install_guard()
    finally:
        _replay_names.reset(token)
    outcome = TEST/'outcomes.json'
    check(outcome.is_file(),'Missing completed A3 outcome receipt')
    old=verified(TEST/'predictions.json')
    public=verified(TEST/'base/plan.json')['questions']
    rows={u:q['row'] for u,q in plan['questions'].items()}
    check(public.keys()==rows.keys() and all(q['row']==rows[u] for u,q in public.items()),'A3 public row drift')
    check(verified(TEST/'reader-binding.json')==dict(selected=dict(arm=Z,adapter_digest=M2T),
                                                     predictions=key(old)),'A3 reader binding drift')
    # The original reader checks A3 admission, its exact arm set and its prediction
    # binding. The completed-stage branch never needs media or a second raw label read.
    pairs={u:q['views'][Z]['clips'][-2:] for u,q in verified(TEST/'trained/plan.json')['questions'].items()}
    # V1's 12-07 opaque integrity manifest records this file after A3 completed.
    # Check the historical inode and change time without opening the outcome here.
    def historical_receipt():
        st=outcome.stat()
        check((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==A3_OUTCOME_STAT,
              'A3 outcome archive changed')
    historical_receipt()
    expected=verified(ZOOM/'registration.json')['groups']['label_stream_only'][str(raw['test'])]
    # Validate provenance on the very bytes consumed by s7.read in the original
    # reader. Its normal envelope verification and admission checks still run.
    import json
    source={}
    class ReplayPath(type(ART)):
        def read_bytes(self):
            raw=super().read_bytes()
            if self==outcome:
                envelope=json.loads(raw)
                check(envelope['payload']['label_file_sha256']==expected,'A3 label-stream digest mismatch')
                source['outcome_receipt_sha256']=envelope['sha256']
            return raw
    joined=gates.outcome_once('test',old,rows,{},pairs,root=ReplayPath(ART))
    check('outcome_receipt_sha256' in source,'A3 did not replay its committed test receipt')
    historical_receipt()
    check(joined.keys()==rows.keys(),'A3 outcome receipt mismatch')
    gold={u:o[0] for u,o in joined.items()}
    check(all(type(i) is int and 0<=i<len(rows[u]['options']) for u,i in gold.items()),'Invalid A3 gold index')
    return gold,dict(source,outcomes_sha256=key(joined),original_label_stream_sha256=expected)

def summarize(rows,gold):
    import numpy as np
    uids=sorted(rows)
    check(rows.keys()==gold.keys(),'Incomplete score join')
    videos,group=np.unique([rows[u]['video'] for u in uids],return_inverse=True)
    n=len(uids)
    counts=np.bincount(group)
    draws=np.random.default_rng(42).integers(len(videos),size=(5000,len(videos)))
    denom=counts[draws].sum(axis=1)
    def ci(v):
        totals=np.bincount(group,weights=v,minlength=len(videos))
        return np.percentile(100*totals[draws].sum(axis=1)/denom,[2.5,97.5]).tolist()
    flags={a:np.array([rows[u]['predictions'][a]==gold[u] for u in uids],dtype=int) for a in ARMS}
    arms={}
    for a,v in flags.items():
        tokens=[rows[u]['visual_tokens'][a] for u in uids]
        arms[a]=dict(correct=int(v.sum()),questions=n,accuracy_pct=100*float(v.mean()),ci95_pct=ci(v),
                     mean_visual_tokens_per_question=float(np.mean(tokens)),visual_tokens_range=[min(tokens),max(tokens)])
    contrasts={}
    for a,b in [*((a,R8) for a in ARMS if a!=R8),(ZA,S),(P,ZA)]:
        delta=flags[a]-flags[b]
        contrasts[a+' minus '+b]=dict(net=int(delta.sum()),fixes=int((delta>0).sum()),breaks=int((delta<0).sum()),
                                      delta_pp=100*float(delta.mean()),ci95_pp=ci(delta))
    return dict(study='T2',classification=LABEL,test_reused=True,prior_uses=['GRPO v5','A3 M2T-Z, 2026-12-05'],
                questions=n,videos=len(videos),arms=arms,paired=contrasts,
                p1a_trigger_count=sum(r['trigger'] for r in rows.values()),
                p1a_changed_pair_count=sum(r['changed'] for r in rows.values()),
                bootstrap=dict(unit='whole video',weight='question',draws=5000,seed=42,interval='percentile 95%'))

def score():
    with scoring_scope() as (plan,rows,packet):
        gold,source=a3_gold(plan)
    return signed(ROOT/'summary.json',dict(summarize(rows,gold),commit=key(packet),source=source))

if __name__=='__main__':
    import json
    print(json.dumps(score(),indent=2))
