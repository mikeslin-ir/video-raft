"""Reproduce the Stage 0 residual and pick three policies on the open screen, on CPU."""
import struct
import zipfile
import numpy as np
import torch
from numpy.lib import format
from stage import (ART, OPEN_FEATURES_SHA, SELECTOR, EVIDENCE, CHECKPOINTS, POLICY, SPLIT,
                   archived_input, check_open, cpu_only, population_ids, indexed, locked_json, module_at, require, sha)

REL = ['score','rank','time','even6_stem_max','even6_stem_mean','all_stem_max',
       'all_stem_mean','sentence_stem_max','caption_frame_agreement','frame_gap',
       'frame_entropy','caption_gap','caption_entropy']

def selected_rows(path, key, indices):
    """Seek directly into stored NPY members. No full validation feature decompression."""
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo(key+'.npy')
    require(member.compress_type==zipfile.ZIP_STORED, 'Expected an uncompressed NPY')
    with path.open('rb', buffering=0) as f:
        f.seek(member.header_offset)
        header = f.read(30)
        require(header[:4]==b'PK\x03\x04', 'Bad ZIP header')
        f.seek(sum(struct.unpack('<HH',header[26:])),1)
        require(format.read_magic(f)==(1,0), 'NPY version')
        shape,fortran,dtype = format.read_array_header_1_0(f)
        require(not fortran and not dtype.hasobject, 'Invalid row representation')
        offset = f.tell()
        stride = int(np.prod(shape[1:]))*dtype.itemsize
        result = np.empty((len(indices),*shape[1:]),dtype=dtype)
        for i,j in enumerate(indices):
            require(0<=j<shape[0], 'Invalid row index')
            f.seek(offset+int(j)*stride)
            result[i] = np.frombuffer(f.read(stride),dtype=dtype).reshape(shape[1:])
    return result

def train_features(train):
    data = torch.load(SELECTOR/'features-train.pt',weights_only=True,mmap=True,map_location='cpu')
    uids = data['uids']  # Preserve the original reduction order.
    require(set(uids)==train.keys() and len(uids)==len(train),'Training feature population')
    path = EVIDENCE/'evidence-train.npz'
    with np.load(path) as archive:
        evidence_uids = archive['uids'].tolist()
    lookup = {u:i for i,u in enumerate(evidence_uids)}
    require(len(evidence_uids)==len(lookup)==3229 and lookup.keys()==train.keys(),'Training UID index')
    jx = [lookup[u] for u in uids]
    rel = selected_rows(path,'rel',jx).astype(float)
    clip_rows = selected_rows(path,'clip_rows',jx)
    ids = data['ids']
    catalog_rows = sorted({int(j) for row,pool in zip(clip_rows,ids) for j in row[:len(pool)]})
    catalog = dict(zip(catalog_rows,selected_rows(path,'clip_ids',catalog_rows).tolist()))
    valid = data['valid'].numpy()
    for row,pool,mask in zip(clip_rows,ids,valid):
        require(pool==[catalog[j] for j in row[:len(pool)]] and
                np.array_equal(mask,np.arange(len(mask))<len(pool)), 'Candidate order')
    gold = data['gold'].numpy()
    require(not (gold & ~valid).any(), 'Positive padding')
    return rel,gold,valid

def open_features(uids):
    allowed = population_ids()
    require(len(uids)==len(allowed) and set(uids)==allowed.keys(),'Unauthorized feature population')
    path = ART/'open-features.npz'
    require(sha(path)==OPEN_FEATURES_SHA,'Open feature checksum')
    with np.load(path,allow_pickle=False) as archive:
        keys = archive['uids'].tolist()
        require(keys==sorted(allowed),'Open feature UID index')
        lookup = {u:i for i,u in enumerate(keys)}
        ix = [lookup[u] for u in uids]
        tensors = {k:torch.from_numpy(archive[k][ix]) for k in ('q','clips','meta','valid')}
        ids = [[c for c in row if c] for row in archive['ids'][ix].tolist()]
        return archive['rel'][ix].astype(float),archive['gold'][ix],tensors['valid'].numpy(),ids,tensors

def center(x,valid):
    means = np.where(valid[:,:,None],x,0).sum(1)/valid.sum(1)[:,None]
    return x-means[:,None,:],means

def fit(x,g,v):
    centered,_ = center(x,v)
    target = g-g.sum(1)[:,None]/v.sum(1)[:,None]
    w = (v/v.sum(1)[:,None])*g.any(1)[:,None]
    w /= w.sum()
    sd = np.sqrt((w[:,:,None]*centered**2).sum(axis=(0,1)))
    z = centered/sd
    cosine = z[:,:,0]
    slope = max(0.,(w*cosine*target).sum()/(w*cosine**2).sum())
    design = z[:,:,1:].reshape(-1,12)
    residual = target-slope*cosine
    weights = np.linalg.solve(design.T@(w.reshape(-1,1)*design)+.1*np.eye(12),
                              design.T@(w*residual).ravel())
    return dict(features=REL,centering='subtract the valid candidate mean within each question',
                train_weighted_raw_means=(w[:,:,None]*x).sum((0,1)).tolist(),
                train_weighted_centered_means=(w[:,:,None]*centered).sum((0,1)).tolist(),
                sd=sd.tolist(),slope=slope,ridge=.1,weights=weights.tolist())

def evaluate(score,g,v):
    order = np.argsort(-np.where(v,score,-np.inf),kind='stable')
    sorted_gold = np.take_along_axis(g,order,axis=1)
    hit,baseline = sorted_gold[:,:2].any(1),g[:,:2].any(1)
    auc = []
    for s,y,valid in zip(score,g,v):
        diffs = s[y,None]-s[valid & ~y]
        if diffs.size:
            auc.append(np.mean(.5+.5*np.sign(diffs)))
    return dict(auc=float(np.mean(auc)),auc_questions=len(auc),hit2=int(hit.sum()),
                hit8=int(sorted_gold[:,:8].any(1).sum()),fixes=int((hit&~baseline).sum()),
                breaks=int((~hit&baseline).sum())),order

def old_policies(data,ids):
    policies = module_at(POLICY)
    choices = {}
    for name,(folder,digest) in CHECKPOINTS.items():
        path = SELECTOR/'runs'/folder/'best.pt'
        require(sha(path)==digest,'Checkpoint mismatch '+name)
        model = policies.Policy(2560,256).eval()
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state'])
        picks = []
        with torch.inference_mode():
            for start in range(0,len(ids),32):
                batch = slice(start,start+32)
                scores = model(data['q'][batch],data['clips'][batch].float(),data['meta'][batch],data['valid'][batch])
                for s,pool in zip(scores,ids[batch]):
                    s = s[:len(pool)]
                    rank = s.argsort(descending=True,stable=True)[:2].tolist()
                    pair = policies.select(s,'C' if name=='E1' else 'A',2)
                    require(tuple(sorted(rank))==pair, 'Decoder disagreement '+name)
                    picks.append(rank)
        choices[name] = picks
    return choices

def run():
    cpu_only()
    torch.set_num_threads(2)
    questions = archived_input('manifest.json')['questions']
    check_open(questions)
    uids = list(questions)
    train = dict(indexed(SPLIT/'train.jsonl'))
    require(len(train)==3229 and train.keys().isdisjoint(uids),'Train split')
    x,g,v = train_features(train)
    require((int(v.sum()),int(g.sum()),int(g.any(1).sum()))==(99869,4713,2983),'Train census')
    model = fit(x,g,v)
    x,g,v,ids,data = open_features(uids)
    for u,pool,y in zip(uids,ids,g):
        q = questions[u]
        require(pool[:8]==q['views']['R8']['clips'] and
                (np.where(y)[0]+1).tolist()==q['clue_ranks'],'Open annotation alignment')
    centered,means = center(x,v)
    z = centered/model['sd']
    scores = model['slope']*z[:,:,0]+z[:,:,1:]@model['weights']
    metrics,order = evaluate(scores,g,v)
    require(round(metrics['auc'],4)==.8330 and abs(model['slope']-.06119)<.00001 and
            [metrics[k] for k in ('auc_questions','hit2','hit8','fixes','breaks')]==[213,130,176,36,8],
            f'Fit reproduction failed {metrics}')
    picks = old_policies(data,ids)
    results = {}
    for i,u in enumerate(uids):
        top = {a:r[i] for a,r in picks.items()}
        top['NEW'] = order[i,:2].tolist()
        results[u] = dict(ids=ids[i],scores=scores[i,:len(ids[i])].tolist(),means=means[i].tolist(),
                          top2_by_score=top,display={a:sorted(pair) for a,pair in top.items()})
    for arm,expected in [('E0',113),('E1',115)]:
        require(sum(g[i,results[u]['display'][arm]].any() for i,u in enumerate(uids))==expected,arm+' hit@2')
    locked_json(ART/'fit.json',dict(model=model,metrics=metrics,train_questions=len(train),
                train_eligible=2983,open_questions=len(uids),e1_decoder_agreement=len(uids)))
    locked_json(ART/'picks.json',results)
    print('Train 3229 / 2983 eligible. Open',metrics,'slope',model['slope'],'E1 agreement 231/231',flush=True)

if __name__=='__main__':
    run()
