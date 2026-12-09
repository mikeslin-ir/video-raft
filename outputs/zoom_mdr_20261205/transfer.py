"""Z3 LV features with S7's exact text stores, encoders and per-option match."""
from collections import defaultdict
from contextlib import ExitStack, closing
import hashlib
import numpy as np
from context_z import ART, OUT, check, key, read, signed, module_file, sha, verified
import s7

def adapters():
    import s7_features as f
    f.ART = ART
    return f

def lv_bank(rows,ranks,clips,cards):
    from gates import authorize,registration
    from runtime_z import hardware
    from encoder_probe import validated_probe
    from s7_state import AMENDMENT
    authorize('lvbench')
    parent = s7.read(s7.ART/'freeze.json')
    check(key([rows,ranks,clips])==parent['lvbench_input_hash'],'LV source changed')
    parity = validated_probe(sha(s7.ART/AMENDMENT))
    f = adapters()
    schedule = module_file('s7_encoder_schedule',s7.CODE/'launch.py')
    schedule.ART = ART
    root = ART/'features'
    for name in ('qwen','siglip'):
        old = s7.ART/'features'/(name+'-todo.json')
        check(sha(old)==parent['files'][str(old)],'Encoder work list changed')
        s7.commit(root/old.name,read(old))
        batches = schedule.feature_batches(name,registration())
        if batches:
            hardware().launch_workers('lvbench',name,batches,cards)
    # S7 validates vector widths, normalization, exact keys, shards and cache identity.
    schedule.validated_probe = lambda identity: parity
    schedule.validate_features(registration())
    features = reconstruct(f,rows,ranks,clips,[s7.LV/f'siglip-{i}.sqlite' for i in range(2)])
    persist(rows,ranks,clips,features)
    return features

def reconstruct(f,rows,ranks,clips,frame_dbs):
    queries,sentences = f.texts(rows,clips)
    banks = {name:f.vectors(name,need,True) for name,need in f.required_texts(queries,sentences).items()}
    def stack(name,role,seq):
        width = 2560 if name=='qwen' else 1152
        return np.stack([f.upstream.normalized(banks[name][role,t],width) for t in seq])
    uses = defaultdict(list)
    arrays,features = {},{}
    for u in sorted(rows):
        n = len(rows[u]['options'])
        seq = queries[u]
        arrays[u] = stack('siglip','query',[seq[0],*seq[n+1:]]),stack('qwen','query',seq)
        count = len(ranks[u])
        rel = np.zeros((count,len(f.upstream.REL)),np.float32)
        rel[:,:3] = f.metadata(ranks[u],clips)
        opt = np.zeros((count,n,len(f.upstream.OPT)),np.float32)
        features[u] = rel,opt
        for j,r in enumerate(ranks[u]):
            uses[r['clip_id']].append((u,j))
    with ExitStack() as scope:
        dbs = [scope.enter_context(closing(f.ro(p))) for p in frame_dbs]
        for c,items in uses.items():
            clip = clips[c]
            db = dbs[hashlib.sha256(clip['video_id'].encode()).digest()[0]%len(dbs)]
            fr = f.upstream.images(db,clip['frame_files'])
            six = f.upstream.solver_indices(len(fr))
            cap = stack('qwen','document',sentences[c])
            for u,j in items:
                rel,opt = features[u]
                f.upstream.match(fr,six,cap,*arrays[u],opt[j],rel[j])
    return features

def persist(rows,ranks,clips,features):
    from v5_common import atomic
    def write(stream):
        us = sorted(rows)
        np.savez_compressed(stream,uids=us,clip_ids=[c['clip_id'] for u in us for c in ranks[u]],
            nclips=[len(ranks[u]) for u in us],nopts=[len(rows[u]['options']) for u in us],
            rel=np.concatenate([features[u][0] for u in us]),
            gain_even6=np.concatenate([features[u][1][:,:,0].ravel() for u in us]),
            sentence_option=np.concatenate([features[u][1][:,:,2].ravel() for u in us]),
            gain_all=np.concatenate([features[u][1][:,:,1].ravel() for u in us]),
            sentence_joint=np.concatenate([features[u][1][:,:,3].ravel() for u in us]))
    path = ART/'features/lv-options.npz'
    atomic(path,write)
    signed(ART/'features/lv-options.json',dict(sha256=sha(path),input=key([rows,ranks,clips])))
    return features

def smoke_lv_bank(rows,ranks,clips,cards):
    from encoder_probe import validated_probe
    from s7_state import AMENDMENT
    from gates import registration
    from runtime_z import hardware
    from s7_encoders import BATCH
    parity = validated_probe(sha(s7.ART/AMENDMENT))
    root = ART/'smoke/lvbench'
    f = adapters()
    schedule = module_file('s7_smoke_encoder_schedule',s7.CODE/'launch.py')
    schedule.ART = root
    f.ART = root
    try:
        required = f.required_texts(*f.texts(rows,clips))
        counts = {}
        for name in ('qwen','siglip'):
            # Select from the frozen missing list even after a partial run.
            todo = s7.ART/'features'/(name+'-todo.json')
            check(sha(todo)==s7.read(s7.ART/'freeze.json')['files'][str(todo)],'Encoder work list drift')
            work = [v for v in read(todo) if tuple(v) in required[name]]
            check(work,'Smoke must freshly exercise '+name)
            s7.commit(root/'features'/todo.name,work)
            batches = schedule.feature_batches(name,registration())
            if name=='qwen' and not (root/'recovered.json').exists():
                first = sorted(work,key=lambda v:len(v[1]))[:BATCH]
                check(len({f.shard(*v) for v in first})>=2,'Recovery needs a multi-shard batch')
                batches = [first,*[b for b in batches if b!=first]]
            if batches:
                hardware().launch_workers('smoke/lvbench',name,batches,cards)
            check(not schedule.feature_batches(name,registration()),'Incomplete smoke encoder shards')
            counts[name] = len(work)
        check(verified(root/'recovered.json')['batch']==verified(root/'lost.json')['batch'],
              'Encoder loss was not recovered')
        schedule.validated_probe = lambda identity: parity
        schedule.validate_features(registration())
        features = reconstruct(f,rows,ranks,clips,[s7.LV/f'siglip-{i}.sqlite' for i in range(2)])
        signed(root/'encoders.json',dict(counts=counts,parity=parity,
                                        validation=sha(root/'features/validated.json')))
        return features
    finally:
        f.ART = ART
