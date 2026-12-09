"""Incremental range of displayed frame option differences over the eight thumbnails."""
from contextlib import ExitStack, closing
from functools import lru_cache
from itertools import combinations
import hashlib
import numpy as np
from p1_common import DATA,A4
from context_z import check
from method import standard
from layouts import density

def replay(split,rows,ids,clips,scores):
    import s7_features as f
    queries,_=f.texts(rows,{})
    f.ART=A4
    joint={u:q[1+len(rows[u]['options']):] for u,q in queries.items()}
    need={('query',t) for q in joint.values() for t in q}
    bank=f.vectors('siglip',need,True)
    check(bank.keys()==need,'Missing option embeddings')
    paths=([f.LV/f'siglip-{j}.sqlite' for j in range(2)] if split=='lvbench' else
           [DATA/'frame_selector_20261127/siglip/features'/('val.sqlite' if split=='open' else 'train.sqlite')])
    result={}
    with ExitStack() as ctx:
        db=[ctx.enter_context(closing(f.ro(path))) for path in paths]
        @lru_cache(256)
        def image(cid):
            clip=clips[cid]
            shard=hashlib.sha256(clip['video_id'].encode()).digest()[0]%len(db)
            return f.upstream.images(db[shard],clip['frame_files'])
        for u in sorted(rows,key=lambda u:(rows[u]['video_id'],u)):
            pool=ids[u]
            q=np.stack([f.upstream.normalized(bank['query',t],1152) for t in joint[u]])
            frames=[image(c)@q.T for c in pool]
            thumb=np.stack([v[(len(v)-1)//2] for v in frames[:8]])
            dense=[v[density.sample([len(v)],12,False)[0]] for v in frames]
            a,b=np.triu_indices(len(q),1)
            tv=thumb[:,a]-thumb[:,b]
            dv=[v[:,a]-v[:,b] for v in dense]
            lo,hi=tv.min(0),tv.max(0)
            sd=np.vstack(dv).std(0,dtype=float)
            sd=np.where(sd>0,sd,1.)
            low=np.minimum(lo,[v.min(0) for v in dv])
            high=np.maximum(hi,[v.max(0) for v in dv])
            i,j=np.triu_indices(len(pool),1)
            gain=((np.maximum(high[i],high[j])-np.minimum(low[i],low[j])-(hi-lo))/sd).mean(1)
            s=standard(scores[u])
            best=np.argmax(s[i]+s[j]+gain)
            result[u]=[pool[i[best]],pool[j[best]]]
    return result
