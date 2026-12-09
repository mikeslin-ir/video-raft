import math

def rotation(n, shift):
    return [(i+shift) % n for i in range(n)]

def shifts(n):
    return [i*n//4 for i in range(4)] if n in (7, 8) else list(range(n))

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

def two(n):
    return [0,n//2]

def outcome(score,ks):
    records=[r for r in score['shifts'] if r['k'] in ks]
    assert [r['k'] for r in records]==ks
    n=len(records[0]['E'])
    labels=list('ABCDEFGH'[:n])
    if ks==shifts(n):
        result=aggregate(labels,records,score['gold'])
        return result['prediction']==score['gold'],result['logp_gold']
    total=[0.]*n
    for r in records:
        for j,x in zip(r['order'],r['E'],strict=True):
            total[j]+=x/len(ks)
    best=max(total)
    z=best+math.log(sum(math.exp(x-best) for x in total))
    return labels[total.index(best)]==score['gold'],total[labels.index(score['gold'])]-z
