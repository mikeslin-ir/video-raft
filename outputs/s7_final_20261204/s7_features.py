"""Frozen S1. Rebuild its input matrix from the original per-option embedding join."""
from s7 import ART, BASE, CODE, DB, FIT_HASH, LV, OUT, PER, S1, check, commit, key, read, sha, sources
from collections import defaultdict
from contextlib import ExitStack, closing
import hashlib
import re
import sqlite3
import sys
import time
import numpy as np

sys.path.insert(0,str(PER))
import evidence as upstream
from corpus import ro
from vendor.utils.data import question_options

def texts(rows, clips):
    queries, sentences = {}, {}
    for u,row in rows.items():
        opts, embedded = question_options(row)
        stem = row['question'].strip()
        if embedded:
            stem = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*',stem,maxsplit=1)[0].strip()
        opts = [opts[k].strip() for k in sorted(opts)]
        queries[u] = [stem,*opts,*[stem+' '+o for o in opts]]
    for c,clip in clips.items():
        sentences[c] = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',clip['caption'].strip())]
        check(all(sentences[c]),'Empty caption sentence: '+c)
    return queries,sentences

def required_texts(queries,sentences):
    q = {('query',s) for v in queries.values() for s in v}
    return dict(qwen=q | {('document',s) for v in sentences.values() for s in v},
                siglip={('query',s) for v in queries.values() for s in [v[0],*v[(len(v)+1)//2:]]})

def local_db(name, card):
    return ART/'features'/f'{name}-{card}.sqlite'

def shard(role,text):
    return hashlib.sha256((role+'\0'+text).encode()).digest()[0]%4

def vectors(name,need,load):
    """Resolve each exact (encoder, role, text) in the original then S7 stores."""
    values = {}
    with closing(ro(DB/'texts.sqlite')) as corpus, closing(ro(DB/f'{name}.sqlite')) as db:
        check(dict(db.execute('select * from meta')).get('complete')=='1','Incomplete encoder')
        for role,text in sorted(need):
            found = corpus.execute('select id from texts where role=? and text=?',(role,text)).fetchone()
            if found:
                column = 'vec' if load else '1'
                rec = db.execute(f'select {column} from vectors where id=?',found).fetchone()
                if rec:
                    values[role,text] = rec[0]
    for card in range(4):
        path = local_db(name,card)
        if path.exists():
            with closing(ro(path)) as db:
                for role,text in (k for k in need-values.keys() if shard(*k)==card):
                    rec = db.execute('select vec from vectors where role=? and text=?',(role,text)).fetchone()
                    if rec:
                        values[role,text] = rec[0] if load else 1
    return values

def missing(queries,sentences):
    return {name:sorted(need-vectors(name,need,False).keys())
            for name,need in required_texts(queries,sentences).items()}

def model():
    check(sha(S1/'fit.json')==FIT_HASH,'Frozen S1 fit changed')
    m = read(S1/'fit.json')['model']
    check(m['features']==list(upstream.REL),'Feature order changed')
    return m

def choose(rel,valid):
    m = model()
    x = rel.astype(float)
    centered = x - (np.where(valid[:,:,None],x,0).sum(1)/valid.sum(1)[:,None])[:,None,:]
    z = centered/m['sd']
    scores = m['slope']*z[:,:,0]+z[:,:,1:]@m['weights']
    check(np.isfinite(scores).all(),'Invalid S1 scores')
    order = np.argsort(-np.where(valid,scores,-np.inf),kind='stable')[:,:2]
    return order

def metadata(rank,clips):
    ids = [c['clip_id'] for c in rank]
    x = np.array([[c['score'],clips[i]['start_time'],clips[i]['end_time'],j]
                  for j,(c,i) in enumerate(zip(rank,ids))], dtype=np.float32)
    x[:,1:3] /= max(1.,x[:,2].max())
    x[:,3] /= len(rank)-1
    return np.stack((x[:,0],x[:,3],x[:,1:3].mean(1)),axis=1)

def reconstruct(stage, rows, ranks, clips):
    queries,sentences = texts(rows,clips)
    banks = {name:vectors(name,need,True) for name,need in required_texts(queries,sentences).items()}
    for name,need in required_texts(queries,sentences).items():
        check(need==banks[name].keys(),f'{stage}: missing {len(need-banks[name].keys())} exact {name} text vectors')
    def stack(name,role,seq):
        return np.stack([upstream.normalized(banks[name][role,s],1152 if name=='siglip' else 2560) for s in seq])
    uids = sorted(rows)
    rel = np.zeros((len(uids),32,13),np.float32)
    valid = np.zeros(rel.shape[:2],bool)
    use = defaultdict(list)
    arrays = {}
    for i,u in enumerate(uids):
        rank = ranks[u]
        n = len(rows[u]['options'])
        v = queries[u]
        arrays[u] = stack('siglip','query',[v[0],*v[1+n:]]),stack('qwen','query',v)
        valid[i,:len(rank)] = True
        rel[i,:len(rank),:3] = metadata(rank,clips)
        for j,c in enumerate(rank):
            use[c['clip_id']].append((i,j,u,n))
    cg = BASE/'frame_selector_20261127/siglip/features'
    paths = ([LV/f'siglip-{i}.sqlite' for i in (0,1)] if stage=='lvbench' else
             [cg/('test.sqlite' if stage=='test' else 'val.sqlite')])
    with ExitStack() as scope:
        dbs = [scope.enter_context(closing(ro(p))) for p in paths]
        for c,uses in use.items():
            clip = clips[c]
            db = dbs[hashlib.sha256(clip['video_id'].encode()).digest()[0]%len(dbs)]
            fr = upstream.images(db,clip['frame_files'])
            six = upstream.solver_indices(len(fr))
            cap = stack('qwen','document',sentences[c])
            for i,j,u,n in uses:
                upstream.match(fr,six,cap,*arrays[u],np.empty((n,5),np.float32),rel[i,j])
    return rel,valid

def cached_cg(stage,rows,ranks):
    split = 'test' if stage=='test' else 'val'
    with np.load(DB/f'evidence-{split}.npz',allow_pickle=False) as a:
        pos = {u:i for i,u in enumerate(a['uids'].tolist())}
        ix = [pos[u] for u in sorted(rows)]
        cat = a['clip_ids']
        counts = a['nclips'][ix]
        for u,j,n in zip(sorted(rows),a['clip_rows'][ix],counts):
            check(cat[j[:n]].tolist()==[c['clip_id'] for c in ranks[u]],'Cached candidate order '+u)
        return a['rel'][ix], np.arange(32)<counts[:,None]

def parity():
    rows,ranks,clips = sources('open')
    rel,valid = reconstruct('open',rows,ranks,clips)
    path = S1/'open-features.npz'
    check(sha(path)=='814725a4e912a29ff6b8d1815805ea5258642f105f43955b2f77ef3b0717a1a0'
          and sha(S1/'picks.json')=='f75fc3120dc47d25402b630aa4b8ffa6234b9e206b142a9660f2ac3e09662dfd',
          'Open reference changed')
    with np.load(path,allow_pickle=False) as a:
        check(a['uids'].tolist()==sorted(rows) and np.array_equal(valid,a['valid']),'Open identity/mask')
        check([[c for c in r if c] for r in a['ids'].tolist()]==
              [[c['clip_id'] for c in ranks[u]] for u in sorted(rows)], 'Open candidate IDs')
        diff = float(np.abs(rel-a['rel']).max())
        check(diff<=1e-6,f'Open features drift: {diff:g}')
    cache,mask = cached_cg('open',rows,ranks)
    check(np.array_equal(mask,valid) and np.max(np.abs(cache-rel))<=1e-6,'CG archive mismatch')
    expected = read(S1/'picks.json')
    order = choose(rel,valid)
    for u,r in zip(sorted(rows),order):
        check(r.tolist()==expected[u]['top2_by_score']['NEW'] and sorted(r)==expected[u]['display']['NEW'],
              'Open pick drift: '+u)
    print(f'Open parity: {len(rows)} questions, {valid.sum()} candidates, max abs error {diff:g}, 231 identical picks',flush=True)
    return diff

def picks(stage, rows,ranks,clips):
    rel,valid = (reconstruct(stage,rows,ranks,clips) if stage=='lvbench' else cached_cg(stage,rows,ranks))
    order = choose(rel,valid)
    return {u:[ranks[u][i]['clip_id'] for i in sorted(pair)] for u,pair in zip(sorted(rows),order)}

if __name__=='__main__':
    parity()
