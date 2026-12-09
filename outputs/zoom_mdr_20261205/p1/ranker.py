"""All-pairs equal-question squared ranking loss, solved by exact moments."""
from itertools import combinations
import numpy as np
from method import standard, contrast

RIDGE = 0.1
FEATURES = ['s1_max','s1_min','better_rank','worse_rank','time_gap','zall_contrast']

def features(scores, time, option):
    i,j=np.triu_indices(len(scores),1)
    s=standard(scores)
    delta=np.stack([contrast(option,scores,a,b)[0] for a,b in combinations(range(option.shape[1]),2)])
    sep=np.abs(delta[:,i]-delta[:,j]).mean(0)
    x=np.column_stack((np.maximum(s[i],s[j]),np.minimum(s[i],s[j]),i/(len(s)-1),
                       j/(len(s)-1),np.abs(time[i]-time[j]),sep))
    return i,j,x

def independent(scores,time,option,weights):
    """Separate clip/option enumeration, normalization and winner reduction."""
    def norm(v):
        v=np.asarray(v,dtype='float64')
        return (v-np.mean(v))/np.std(v) if np.max(v)!=np.min(v) else np.zeros(len(v))
    s=norm(scores)
    contrasts=[]
    for b in range(option.shape[1]):
        for a in range(b):
            vals=option[:,a].astype(float)-option[:,b].astype(float)
            contrasts.append((norm(vals[:,1])+norm(vals[:,3]))*.5)
    d=np.column_stack(contrasts)
    best=None
    for i in range(len(s)-1):
        for j in range(i+1,len(s)):
            f=[max(s[i],s[j]),min(s[i],s[j]),i/(len(s)-1),j/(len(s)-1),
               abs(float(time[i])-float(time[j])),np.mean(abs(d[i]-d[j]))]
            score=sum(a*b for a,b in zip(weights,f))
            if best is None or score>best[0]:
                best=(score,[i,j])
    return best[1]

def moments(x,hit):
    pos,neg=x[hit],x[~hit]
    a,b=pos.mean(0),neg.mean(0)
    # E[(p-n)(p-n)^T] over the complete Cartesian product.
    return pos.T@pos/len(pos)+neg.T@neg/len(neg)-np.outer(a,b)-np.outer(b,a),a-b

def solve(stats,d):
    h,b=(
        np.mean([v[0][:d,:d] for v in stats],axis=0),np.mean([v[1][:d] for v in stats],axis=0))
    matrix=h+RIDGE*np.eye(d)
    w=np.linalg.solve(matrix,b)
    return w,dict(condition=float(np.linalg.cond(matrix)),gradient=float(np.max(np.abs(matrix@w-b))),
                  loss=float(1-w@b),eligible=len(stats))
