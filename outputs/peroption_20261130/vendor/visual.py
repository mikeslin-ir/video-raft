"""Read-only SigLIP join. Only features and ordered candidate identities enter the model."""
from collections import Counter
from contextlib import closing
import math
import re
import sqlite3

import numpy as np
import torch
from fit import cpu_only
from logged import packed
from paths import ART, D4, E2, ROOT, read, write
from vendored_policy import Data

FRAME = ROOT / 'frame_selector_20261127'
NAMES = ['retriever', 'rank', 'time_midpoint', 'lexical']
NAMES += [f'{view}_{query}_{stat}' for view in ('six','all')
          for query in ('q','qo') for stat in ('mean','max')]
NAMES += ['redundancy']


def tokens(text):
    return set(re.findall(r'\w+', text.casefold()))


def lexical(caption_tokens, options):
    # Sorted summands make invariance exact even with floating point arithmetic.
    return math.fsum(sorted(len(caption_tokens & o)/max(1,len(o)) for o in options.values()))/len(options)


def vector(blob):
    x = np.frombuffer(blob, '<f2').astype(np.float32)
    assert x.shape == (1152,) and np.isfinite(x).all() and np.linalg.norm(x) > 0
    return x / np.linalg.norm(x)


def solver_indices(n):
    count = min(6,n)
    return [n//2] if count==1 else [int(i*(n-1)/(count-1)) for i in range(count)]


def verify_packs(split, manifest):
    files = {'train':[D4/'prep/train-rows.json.gz', E2/'prep/chain/train.json.gz'],
             'val':[E2/'prep/chain/val.json.gz'], 'test':[D4/'prep/test-rows.json.gz']}[split]
    count = 0
    for path in files:
        for u,p in packed(path).items():
            assert manifest['entries'][u]['top32']==p['ids']
            for item in p['items'] + p['row']['evidence'][:8]:
                paths = manifest['clips'][item['clip_id']]['paths']
                assert item['frame_paths']==[paths[i] for i in solver_indices(len(paths))]
                count += 1
    return count


def build(split):
    data = Data(split)
    manifest = read(FRAME/'manifests'/f'{split}.json')
    parity = verify_packs(split,manifest)
    path = FRAME/'siglip/features'/f'{split}.sqlite'
    counts = Counter()
    unique_ids = sorted({clip for ids in data.ids for clip in ids})
    index = {c:i for i,c in enumerate(unique_ids)}
    n = len(data.uids)
    clip_ix = np.zeros((n,32),np.int32)
    stats = np.zeros((n,32,12),np.float32)
    present = np.zeros((n,32,12),bool)
    queries = np.zeros((n,1152),np.float32)
    pooled = np.zeros((len(unique_ids),1152),np.float32)
    references = [[] for _ in unique_ids]
    by_uid = manifest['entries']
    opts = []
    for i,(u,ids) in enumerate(zip(data.uids,data.ids)):
        assert list(ids)==by_uid[u]['top32']
        opts.append({k:tokens(v) for k,v in by_uid[u]['q']['options'].items()})
        for j,c in enumerate(ids):
            references[index[c]].append((i,j))
            clip_ix[i,j] = index[c]
    stats[:,:,:3] = data.meta[:,:,[0,3,1]].numpy()
    stats[:,:,2] = data.meta[:,:,1:3].mean(-1).numpy()
    present[:,:,:4] = data.valid.numpy()[:,:,None]
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        meta = dict(db.execute('select k,v from meta'))
        assert meta['complete']=='1'
        texts = [{u:vector(b) for u,b in db.execute(f'select id,vec from {t}')}
                 for t in ('questions','question_options')]
        for i,u in enumerate(data.uids):
            if u in texts[0]:
                queries[i] = texts[0][u]
        for h,c in enumerate(unique_ids):
            row = manifest['clips'][c]
            paths = row['paths']
            selection = solver_indices(len(paths))
            sql = 'select id,vec from images where id in (' + ','.join('?' for _ in paths) + ')'
            blobs = dict(db.execute(sql,paths))
            have = np.array([p in blobs for p in paths])
            frames = np.stack([vector(blobs[p]) if p in blobs else np.zeros(1152,np.float32) for p in paths])
            six = frames[selection][have[selection]]
            all_images = frames[have]
            if len(six):
                pooled[h] = six.mean(0)
            caption = tokens(row['caption'])
            counts['unique_with_images'] += int(have.any())
            for i,j in references[h]:
                u = data.uids[i]
                values = opts[i]
                x = lexical(caption, values)
                assert x == lexical(caption,dict(zip(values,reversed(list(values.values())))))
                stats[i,j,3] = x
                counts['candidates'] += 1
                counts['solver_frames'] += len(selection)
                counts['missing_solver_frames'] += len(selection)-len(six)
                counts['all_frames'] += len(paths)
                counts['missing_all_frames'] += len(paths)-len(all_images)
                counts['any_image'] += int(have.any())
                counts['full_images'] += int(have.all())
                counts['any_solver_image'] += int(bool(len(six)))
                counts['complete_inputs'] += int(have.all() and all(u in t for t in texts))
                for v,images in enumerate((six,all_images)):
                    for t,lookup in enumerate(texts):
                        if len(images) and u in lookup:
                            pos = 4+4*v+2*t
                            cos = images @ lookup[u]
                            stats[i,j,pos:pos+2] = [cos.mean(),cos.max()]
                            present[i,j,pos:pos+2] = True
        counts.update(questions=n, unique_clips=len(unique_ids), packed_slots_checked=parity,
                      missing_questions=sum(u not in texts[0] for u in data.uids),
                      missing_question_options=sum(u not in texts[1] for u in data.uids))
    payload = dict(clip_ix=clip_ix, stats=stats, present=present, queries=queries, pooled=pooled)
    scratch = ART/'scratch'
    scratch.mkdir(exist_ok=True)
    torch.save({k:torch.from_numpy(v) for k,v in payload.items()},scratch/f'{split}.pt')
    write(f'coverage-{split}.json',dict(counts))
    print(split,dict(counts),flush=True)


if __name__=='__main__':
    import sys
    cpu_only()
    build(sys.argv[1])
