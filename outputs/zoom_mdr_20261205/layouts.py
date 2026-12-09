"""View construction; the same per-image grids drive planning and inference."""
import reader_v5 as reader
from context_z import check
from stage0_vendor.options import permute

density = reader.density
_base_evidence = density.evidence
density.DENSITIES['double12'] = (12, 131072)

def evidence(plan,u,arm):
    row = _base_evidence(plan,u,arm)
    if arm=='extra':
        row = permute(dict(row,answer=min(row['options'])),list(reversed(range(len(row['options'])))))
    if arm.startswith(('M2-', 'M2T-')) and arm != 'M2T-R8':
        view = plan['questions'][u]['views'][arm]
        n = len(view['clips'])-2
        seen = set()
        for j,item in enumerate(row['evidence']):
            cid = item['clip_id']
            if cid in seen:
                item['caption'] = ''
            seen.add(cid)
            if j >= n:
                times = ', '.join(f'{t:g}' for t in item['frame_timestamps'])
                item['timestamp'] += ' | dense frames (seconds): '+times
    return row

def activate():
    density.evidence = evidence

def hybrid(clips,r8,pair):
    thumb = r8['clips']
    ids = thumb+pair
    idx = [[(len(clips[c]['frame_files'])-1)//2] for c in thumb]
    idx += density.sample([len(clips[c]['frame_files']) for c in pair],12,False)
    paths = [clips[c]['frame_files'][j] for c,ii in zip(ids,idx) for j in ii]
    grids = [density.grid(*density.original(p),65536) for p in paths[:len(thumb)]]
    left = r8['visual_tokens']-density.tokens(grids)
    counts = list(map(len,idx))
    grids += density.allocate(paths[len(thumb):],counts[-2:],262144,left)
    tokens = density.tokens(grids)
    check(tokens<=r8['visual_tokens'], 'M2 allocation exceeds R8')
    return dict(clips=ids,indices=idx,counts=counts,grids=list(map(list,grids)),visual_tokens=tokens)

def g2_pair(pool, clues):
    return sorted(sorted(range(len(pool)), key=lambda i: i not in clues)[:2])

def build(data, arms, zoom=None):
    rows,ids,clips = data['rows'],data['ids'],data['clips']
    questions,used = {},set()
    for u,row in rows.items():
        pool = ids[u]
        r8 = density.make_view(clips,pool[:8],'control')
        views = {}
        for arm in arms:
            if arm in ('R8','extra','M2T-R8'):
                view = r8
            elif arm=='C2':
                view = density.make_view(clips,pool[:8],'double12')
            elif arm in ('R2','zoom'):
                pair = pool[:2] if arm=='R2' else [pool[i] for i in zoom[u]]
                view = density.make_view(clips,pair,'mixed',r8['visual_tokens'])
            else:
                check(arm in ('M2-S1','M2-G2','M2T-S1','M2T-G2','M2T-Z'), 'Unknown view '+arm)
                if arm=='M2T-Z':
                    ranks = zoom[u]
                elif arm in ('M2-S1','M2T-S1'):
                    ranks = sorted(sorted(range(len(pool)),key=lambda i:-data['s1'][u][i])[:2])
                else:
                    ranks = g2_pair(pool,data['clues'][u])
                view = hybrid(clips,r8,[pool[i] for i in ranks])
            used.update(view['clips'])
            views[arm] = view
        questions[u] = dict(row={k:row[k] for k in ('uid','video_id','question','options','retriever')},views=views)
    return dict(questions=questions,clips={c:clips[c] for c in sorted(used)})
