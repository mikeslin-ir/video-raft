from p1_common import install, runtime_dirs, ART, DATA, ROOT
if __name__=='__main__':
    install('fit')
from context_z import check, sha, verified, signed, key, read
runtime_dirs()
from m2_data import PREP, extend, v4, s7
from method import assignment
import fit_clue
import numpy as np
import json
from ranker import FEATURES, RIDGE, features, moments, solve

def training():
    from v5_common import SPLIT_HASH
    check(sha(v4.ROOT/'freeze.json')==SPLIT_HASH,'CG population drift')
    manifest=read(v4.ROOT/'freeze.json')['development']
    us=manifest['questions']
    rec=verified(PREP/'oof.json')
    source=verified(ART/'s1.json')
    check(set(rec['scores'])==set(us) and rec['source_sha256']==sha(ART/'s1.json'),'OOF binding')
    eligible=set(us)
    labels={}
    with (s7.CG/'inputs/train-top8.jsonl').open('rb') as f:
        for line in f:
            u,v=(s.decode() for s in s7.HEADER.match(line).groups())
            if u in eligible:
                row=json.loads(line)
                labels[u]=(v,set(row['gold_evidence_ids']),[c['clip_id'] for c in row['evidence']])
    with np.load(v4.EVIDENCE/'evidence-train.npz') as z:
        lookup={u:j for j,u in enumerate(z['uids'].tolist())}
        ix=[lookup[u] for u in us]
        rel,opt,n,m,cr=(z[k][ix] for k in ('rel','option','nclips','nopts','clip_rows'))
        ids=z['clip_ids']
    valid=np.arange(32)<n[:,None]
    gold=np.zeros_like(valid)
    folds=[]
    pools={}
    for j,u in enumerate(us):
        v,positive,top=labels[u]
        pool=ids[cr[j,:n[j]]].tolist()
        pools[u]=pool
        k=assignment(v)
        check(v not in source['folds'][k]['train_videos'] and len(pool)==len(set(pool)) and
              pool[:8]==top and len(rec['scores'][u])==n[j],'Fit join '+u)
        gold[j,:n[j]]=[c in positive for c in pool]
        folds.append(k)
    check(len(us)==2940 and len(set(us))==2940 and
          set(v for v,_,_ in labels.values())==set(manifest['videos']) and len(manifest['videos'])==747,'Fit identities')
    reproduced=extend({u:dict(video_id=labels[u][0]) for u in us},pools)
    check(reproduced==rec,'Archived OOF scores differ from m2_data reconstruction')
    return us,rel.astype(float),opt,n,m,valid,gold,np.array(folds),rec['scores']

def run():
    us,rel,opt,n,m,valid,gold,fold,oof=training()
    def item(j,s):
        t=rel[j,:n[j],2]
        i,k,x=features(s,t,opt[j,:n[j],:m[j]])
        hit=gold[j,i]|gold[j,k]
        return x,hit
    def stats(j,s):
        x,hit=item(j,s)
        return moments(x,hit) if hit.any() and not hit.all() else None
    eligible=gold.any(1)&((valid&~gold).sum(1)>=2)
    allstats=[stats(j,oof[u]) for j,u in enumerate(us) if eligible[j]]
    models={}
    for d in (5,6):
        w,health=solve(allstats,d)
        models[str(d)]=dict(weights=w.tolist(),health=health)
    signed(ROOT/'model.json',dict(models=models,features=FEATURES,ridge=RIDGE,
           population=key(sorted(us)),oof_sha256=sha(PREP/'oof.json')))
    # Strict nested OOF diagnostics. An outer validation video cannot influence
    # an upstream score used to fit that fold's ranker, even indirectly.
    reports=[]
    for outer in range(5):
        train_stats=[]
        for inner in range(5):
            if inner==outer:
                continue
            selected=(fold!=outer)&(fold!=inner)&gold.any(1)
            model=fit_clue.fit(rel[selected],gold[selected],valid[selected])
            for j in np.flatnonzero((fold==inner)&eligible):
                v=rel[j,:n[j]]
                z=(v-v.mean(0))/model['sd']
                train_stats.append(stats(j,model['slope']*z[:,0]+z[:,1:]@model['weights']))
        weights={d:solve(train_stats,d) for d in (5,6)}
        rows=[]
        for j in np.flatnonzero(fold==outer):
            x,h=item(j,oof[us[j]])
            values={'Zall':x[:,0]+x[:,1]+x[:,5],
                    **{str(d):x[:,:d]@w for d,(w,_) in weights.items()}}
            metrics={}
            for name,v in values.items():
                ordered=np.argsort(-v,kind='stable')
                metric=dict(hit_curve=[int(h[ordered[:k]].any()) for k in (1,2,4,8,16)])
                if h.any() and not h.all():
                    neg=np.sort(v[~h])
                    metric['accuracy']=float(np.mean((np.searchsorted(neg,v[h],'left')+
                        np.searchsorted(neg,v[h],'right'))/(2*len(neg))))
                metrics[name]=metric
            rows.append(metrics)
        summary={}
        for name in rows[0]:
            summary[name]=dict(hit_at_pair=int(sum(r[name]['hit_curve'][0] for r in rows)),
                hit_curve=np.mean([r[name]['hit_curve'] for r in rows],axis=0).tolist(),
                ranking_accuracy=float(np.mean([r[name]['accuracy'] for r in rows if 'accuracy' in r[name]])))
        reports.append(dict(fold=outer,questions=len(rows),zero_reachable=int((~gold.any(1)&(fold==outer)).sum()),
                       eligible=int((eligible&(fold==outer)).sum()),metrics=summary,
                       fits={str(d):health for d,(_,health) in weights.items()}))
        print('fold',outer,summary,flush=True)
    signed(ROOT/'fit-diagnostics.json',dict(label='exploratory dev',folds=reports,hit_curve_k=[1,2,4,8,16],
          zero_reachable=[u for j,u in enumerate(us) if not gold[j].any()],
          no_miss=[u for j,u in enumerate(us) if gold[j].any() and not eligible[j]],models=models))
if __name__=='__main__':
    run()
