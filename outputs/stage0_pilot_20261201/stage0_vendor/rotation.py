"""One conditional-letter request per cyclic shift; align displayed scores to original labels."""
import math
from stage0_vendor.options import rotation, shifts
from stage0_vendor.utils.data import question_options
import re

def shifted(row,k):
    if not k:
        return row
    choices,embedded=question_options(row)
    labels=sorted(choices)
    order=rotation(len(labels),k)
    text=row['question']
    if embedded:
        text=re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*',text,maxsplit=1)[0].strip()
    return dict(row,question=text,options={l:choices[labels[j]] for l,j in zip(labels,order)},
                answer=labels[order.index(labels.index(row['answer']))])

def aggregate(labels,cells,gold):
    n=len(labels)
    assert [c['k'] for c in cells]==shifts(n)
    sums=[0.]*n
    for c in cells:
        order=c['order']
        values=c['E']
        assert order==rotation(n,c['k']) and len(values)==n
        assert all(map(math.isfinite,values)) and abs(sum(map(math.exp,values))-1)<1e-4
        for i,j in enumerate(order):
            sums[j]+=values[i]
    means={l:s/len(cells) for l,s in zip(labels,sums)}
    best=max(means,key=means.get)
    z=means[best]+math.log(sum(math.exp(v-means[best]) for v in means.values()))
    plain=dict(zip(labels,cells[0]['E']))
    return dict(plain=max(plain,key=plain.get),prediction=best,plain_logprobs=plain,
                scores=means,logp_gold=means[gold]-z)

def score(row,engine):
    labels=sorted(row['options'])
    ks=shifts(len(labels))
    # Match the source's four-request native batch limit, including 5/6-shift CG questions.
    records=[]
    for start in range(0,len(ks),4):
        group=ks[start:start+4]
        dists=engine.letters([shifted(row,k) for k in group])
        for k,d in zip(group,dists,strict=True):
            assert d.keys()==row['options'].keys()
            records.append(dict(k=k,order=rotation(len(labels),k),E=[d[l] for l in labels]))
    return dict(uid=row['uid'],video_id=row['video_id'],gold=row['answer'],shifts=records,
                **aggregate(labels,records,row['answer']))
