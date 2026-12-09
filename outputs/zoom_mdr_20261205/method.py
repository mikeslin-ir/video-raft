import hashlib
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from context_z import ART, RULES, check, signed, verified
from v5_common import split, train_features, v4
import numpy as np

def hashed(value):
    return hashlib.sha256(('zoom42/'+value).encode()).digest()

def assignment(video):
    return int.from_bytes(hashed('fold/'+video), 'big') % 5

@lru_cache(1)
def population():
    fit, held, rows = split()
    groups = defaultdict(list)
    for u in fit:
        groups[rows[u]['video']].append(u)
    selected = []
    for video in sorted(groups, key=hashed):
        if len(selected) + len(groups[video]) <= 1024:
            selected.extend(sorted(groups[video]))
    check(len(selected) == 1024, 'Whole-video fit size')
    return sorted(selected), held, rows

def prepare_s1():
    path = ART/'s1.json'
    if path.exists():
        return verified(path)
    subset, _, rows = population()
    fit = split()[0]
    eng, full = train_features()
    folds, oof = [], {}
    for k in range(5):
        train = [u for u in fit if assignment(rows[u]['video']) != k]
        val = [u for u in subset if assignment(rows[u]['video']) == k]
        train_vid = sorted({rows[u]['video'] for u in train})
        val_vid = sorted({rows[u]['video'] for u in val})
        check(set(train_vid).isdisjoint(val_vid), 'OOF leakage')
        model = eng.fit(train)
        for u in val:
            oof[u] = eng.scores[eng.index[u], :len(rows[u]['ids'])].tolist()
        folds.append(dict(fold=k, train_videos=train_vid, evaluated_videos=val_vid, model=model))
    eng.apply(full)
    check(set(oof) == set(subset), 'OOF coverage')
    return signed(path, dict(full=full, folds=folds, oof=oof, subset=subset))

def standard(x):
    x = np.asarray(x, dtype=np.float64)
    return (x-x.mean())/x.std() if np.ptp(x) else np.zeros_like(x)

def contrast(option, scores, a, b):
    # Both arrays contain valid ranks only, in retrieval order.
    check(len(option)==len(scores)>=2 and np.isfinite(option).all() and np.isfinite(scores).all(),
          'Invalid candidate features')
    diff = option[:,a].astype(float)-option[:,b]
    return (standard(diff[:,1])+standard(diff[:,3]))/2, standard(scores)

def zoom_pair(option, scores, a, b):
    d,s = contrast(option,scores,a,b)
    # combinations yields lexicographic rank order, including on exact ties.
    return list(max(combinations(range(len(s)),2),key=lambda p:s[p[0]]+s[p[1]]+abs(d[p[0]]-d[p[1]])))

def leaders(scores):
    return np.argsort(-np.asarray(scores),kind='stable')[:2].tolist()

def inputs(row,arm):
    a,b = row['leaders']
    return [row['reads'][k][b]-row['reads'][k][a] for k in ('R8',arm)]

def ridge(x,y,c):
    # Newton updates on three parameters. The intercept has zero penalty.
    check(len(np.unique(y))==2,'Ridge calibration requires both top-two classes')
    design = np.column_stack((np.ones(len(x)),x))
    penalty = np.array([0.,1./c,1./c])
    beta = np.zeros(3)
    def loss(b):
        z = design@b
        return np.sum(np.logaddexp(0,z)-y*z)+0.5*np.dot(penalty*b,b)
    for _ in range(100):
        z = design@beta
        prob = np.exp(-np.logaddexp(0.,-z))
        grad = design.T@(prob-y)+penalty*beta
        if np.max(np.abs(grad))<1e-8*max(1,len(x)):
            return beta
        hess = design.T@((prob*(1-prob))[:,None]*design)+np.diag(penalty)
        step = np.linalg.solve(hess,grad)
        rate = 1.
        value = loss(beta)
        while loss(beta-rate*step)>value-1e-4*rate*np.dot(grad,step):
            rate *= 0.5
            check(rate>1e-14,'Ridge line search failed')
        beta -= rate*step
    raise ValueError('Ridge fit did not converge')

def fit_rules(rows):
    values = [rows[u] for u in sorted(rows)]
    eligible = [r for r in values if r['gold'] in r['leaders']]
    x = np.array([inputs(r,'zoom') for r in eligible])
    y = np.array([r['gold']==r['leaders'][1] for r in eligible])
    folds = np.array([assignment(r['video']) for r in eligible])
    losses = []
    for c in RULES['ridge_C']:
        loss = 0.
        for k in range(5):
            beta = ridge(x[folds!=k],y[folds!=k],c)
            z = x[folds==k]@beta[1:]+beta[0]
            loss += np.sum(np.logaddexp(0,z)-y[folds==k]*z)
        losses.append(float(loss/len(y)))
    c = RULES['ridge_C'][int(np.argmin(losses))]
    beta = ridge(x,y,c)
    weights = np.arange(21)/20
    def fusion_loss(w):
        loss = 0.
        for k in range(5):
            for r in values:
                if assignment(r['video'])==k:
                    v = (1-w)*np.array(r['reads']['R8'])+w*np.array(r['reads']['R2'])
                    loss += np.logaddexp.reduce(v)-v[r['gold']]
        return float(loss/len(values))
    fl = list(map(fusion_loss,weights))
    best = min(range(len(fl)),key=lambda i:(fl[i],abs(i-10),i))
    return dict(C=c, ridge_cv=losses, coef=beta[1:].tolist(), intercept=beta[0],
                eligible=len(y), R2_weight=weights[best], fusion_cv=fl)

def predict(r,rule):
    a,b = r['leaders']
    reads = r['reads']
    p = dict(R8=a)
    probability = None
    if 'zoom' in reads:
        z = np.dot(rule['coef'],inputs(r,'zoom'))+rule['intercept']
        p.update(zoom=b if z>0 else a,zoom_any=int(np.argmax(reads['zoom'])))
        probability = float(np.exp(-np.logaddexp(0.,-z)))
    if 'R2' in reads:
        w = rule['R2_weight']
        p['C1'] = int(np.argmax((1-w)*np.array(reads['R8'])+w*np.array(reads['R2'])))
    if 'extra' in reads:
        p['C3'] = int(np.argmax(np.array(reads['R8'])+reads['extra']))
    for k in ('C2','M2-G2','M2-S1','M2T-S1','M2T-Z','M2T-R8','M2T-G2'):
        if k in reads:
            p[k] = int(np.argmax(reads[k]))
    return p,probability
