"""One-time CPU export from the reviewed archive layouts and the frozen open manifests."""
import os
import tempfile
from pathlib import Path
import numpy as np
from stage import (ART, EVIDENCE, OPEN_FEATURES_SHA, SELECTOR, archived_input, check_open, cpu_only,
                   locked_json, object_hash, read, require, sha)

# Payload offsets in the ZIP_STORED members of the two original, audited files.
# NPY offsets skip the NPY header. Torch data/0..4 follow features32.prepare's
# q, clips, valid, meta, gold storage order. No pickle or UID directory is needed.
TORCH_ROWS = {
    'q': (477312, '<f4', (2560,)),
    'clips': (5198080, '<f2', (32,2560)),
    'valid': (80728448, '?', (32,)),
    'meta': (80743296, '<f4', (32,4)),
    'gold': (80979456, '?', (32,)),
}
EVIDENCE_ROWS = {
    'uids': (186, '<U5', ()), 'clip_rows': (17348, '<i4', (32,)),
    'rel': (4826713, '<f4', (32,13)), 'clip_ids': (76546, '<U23', ()),
}
CATALOG_ROWS_SHA = '029265dea8a5f5af885fecae2950cb696cdca96e300eee77fa7583e8fde7f7fc'
SOURCE_HASHES = {
    'open-row-index.json': '58a6bfa6e28371718ab3799ffb7102d7e942c065afca6039801d31133977594b',
    'picks.json': 'f75fc3120dc47d25402b630aa4b8ffa6234b9e206b142a9660f2ac3e09662dfd',
    'manifest.json': '82ddfb1a949837aeaf9f7871fc98ace68efbd9c4f0b28e8a03d7789b1f29e6c7',
}

def audited_source(path, size, ctime_ns):
    st = path.stat()
    require((st.st_size,st.st_ctime_ns)==(size,ctime_ns),'Audited source changed '+path.name)
    return path.open('rb',buffering=0)

def rows(stream, layout, indices, count):
    base, dtype, shape = layout
    dtype = np.dtype(dtype)
    stride = int(np.prod(shape))*dtype.itemsize
    out = np.empty((len(indices),*shape),dtype)
    for i,j in enumerate(indices):
        require(0<=j<count,'Invalid open row offset')
        stream.seek(base+j*stride)
        row = stream.read(stride)
        require(len(row)==stride,'Incomplete row')
        out[i] = np.frombuffer(row,dtype=dtype).reshape(shape)
    return out

def export():
    cpu_only()
    density = archived_input('manifest.json')
    questions = density['questions']
    check_open(questions)
    uids = sorted(questions)
    for name,digest in SOURCE_HASHES.items():
        require(sha(ART/name)==digest,'Reviewed open input changed '+name)
    index = read(ART/'open-row-index.json')
    require(index.keys()==questions.keys(),'Open index population')
    ix = [index[u] for u in uids]
    expected = read(ART/'picks.json')
    require(expected.keys()==questions.keys(),'Open reference population')
    with audited_source(EVIDENCE/'evidence-val.npz',5594284,1795984267797414748) as f:
        require(rows(f,EVIDENCE_ROWS['uids'],ix,461).tolist()==uids,'Open UID order')
        rel = rows(f,EVIDENCE_ROWS['rel'],ix,461)
        ranks = rows(f,EVIDENCE_ROWS['clip_rows'],ix,461)
        used = sorted({int(j) for u,row in zip(uids,ranks) for j in row[:len(expected[u]['ids'])]})
        require(object_hash(used)==CATALOG_ROWS_SHA,'Open clip catalog positions changed')
        names = dict(zip(used,rows(f,EVIDENCE_ROWS['clip_ids'],used,5446).tolist()))
    ids = np.full((len(uids),32),'',dtype='<U23')
    for i,u in enumerate(uids):
        pool = expected[u]['ids']
        ordered = [names[j] for j in ranks[i,:len(pool)]]
        require(ordered==pool and ordered[:8]==questions[u]['views']['R8']['clips'],'Open candidate order')
        ids[i,:len(pool)] = ordered
    with audited_source(SELECTOR/'features-val.pt',80995344,1795802151402721477) as f:
        tensors = {k:rows(f,layout,ix,461) for k,layout in TORCH_ROWS.items()}
    require(np.array_equal(ids!='',tensors['valid']),'Open candidate mask')
    path = ART/'open-features.npz'
    with tempfile.NamedTemporaryFile(dir=ART) as tmp:
        np.savez(tmp,uids=np.array(uids),ids=ids,rel=rel,**tensors)
        tmp.flush()
        require(sha(Path(tmp.name))==OPEN_FEATURES_SHA,'Derived open features changed')
        if path.exists():
            require(sha(path)==OPEN_FEATURES_SHA,'Open export drift')
        else:
            os.link(tmp.name,path)
    original = read(ART/'manifest.json')
    check_open(original['questions'])
    density_clips = density['clips']
    extra = {c:v for c,v in original['clips'].items() if c not in density_clips}
    videos = {q['row']['video_id'] for q in questions.values()}
    require(all(v['video_id'] in videos for v in extra.values()),
            'Unexpected clip video')
    locked_json(ART/'open-extra-clips.json',extra)
    print(f'Exported {len(ix)} verified open rows, {len(extra)} additional open clip records.')

if __name__=='__main__':
    export()
