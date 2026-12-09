"""All views use the frozen density renderer; cached scores require identical actions."""
import json
from functools import lru_cache
from paths_b import *
from inventory import render_clip
import density
from prepare import request_index, processor
import records

def g8_pair(ids,g2):
    require(len(g2)==len(set(g2))==2 and set(g2)<=set(ids),'Invalid G2')
    return sorted(g2+[c for c in ids if c not in g2][:6],key=ids.index)

def open_plan(picks=None):
    opened=read(ART/'open.json')
    old=archived_input('manifest.json')
    check_open(old['questions'])
    catalog=read(ART/'catalog.json') if picks is not None else {}
    questions={}
    clips={}
    if picks is not None:
        require(set(picks)=={'clue','replay'} and all(p.keys()==opened.keys() for p in picks.values()),'Incomplete B picks')
    for u,r in opened.items():
        q=old['questions'][u]
        ids=r['ids']
        ceiling=q['views']['R8']['visual_tokens']
        actions={'G8':g8_pair(ids,q['views']['G-control']['clips'])} if picks is None else {
            a:[ids[j] for j in picks[a][u]] for a in picks}
        views={}
        for a,cids in actions.items():
            require(len(cids)==min(len(ids),8 if a=='G8' else 2) and sorted(set(cids),key=ids.index)==cids,'Display order')
            for cid in cids:
                clips[cid]=old['clips'][cid] if cid in old['clips'] else render_clip(catalog[cid])
                require(clips[cid]['video_id']==r['video'],'Cross-video action')
            views[a]=density.make_view(clips,cids,'control' if a=='G8' else 'mixed',ceiling)
        questions[u]=dict(row=q['row'],views=views)
    return dict(questions=questions,clips=clips)

def train_plan(menus):
    catalog=read(ART/'catalog.json')
    train=read(ART/'train.json')
    require(menus.keys()<=train.keys(),'Non-train S3 request')
    clips,questions={},{}
    with (SPLIT/'inputs/train-top8.jsonl').open() as f:
        for row in map(json.loads,f):
            u=row['uid']
            if u not in menus:
                continue
            ids=train[u]['ids']
            require(ids[:8]==[c['clip_id'] for c in row['evidence']],'R8 identity')
            views={}
            for cid in ids:
                require(catalog[cid]['video_id']==row['video_id'],'Cross-video candidate')
                clips[cid]=render_clip(catalog[cid])
            r8=density.make_view(clips,ids[:8],'control')
            for j,c in enumerate(row['evidence']):
                v=clips[c['clip_id']]
                require(all(v[k]==c[k] for k in ('timestamp','caption','start_time','end_time')) and
                        [v['frame_files'][k] for k in r8['indices'][j]]==c['frame_paths'],'Train renderer source')
            for a,pair in menus[u].items():
                require(pair==sorted(set(pair)) and len(pair)==2,'Noncanonical draw')
                views[a]=density.make_view(clips,[ids[j] for j in pair],'mixed',r8['visual_tokens'])
            questions[u]=dict(row={k:row[k] for k in ('uid','video_id','question','options','answer','retriever','question_type')},views=views)
    require(questions.keys()==menus.keys(),'Incomplete S3 plan')
    used={cid for q in questions.values() for v in q['views'].values() for cid in v['clips']}
    return dict(questions=questions,clips={c:clips[c] for c in sorted(used)})

def rotation_set(stage,n):
    if stage in ('open','g8'):
        return shifts(n)
    main=[0,n//2]
    if stage=='signal':
        return main
    require(stage=='audit','Unknown rotation')
    return [k for k in shifts(n) if k not in main][:2]

def requests_for(stage,plan):
    result=request_index(plan,processor())
    return {u:{a:{str(k):cells[str(k)] for k in rotation_set(stage,len(plan['questions'][u]['row']['options']))}
               for a,cells in acts.items()} for u,acts in result.items()}

@lru_cache(1)
def archives():
    packet=pinned(S1/'freeze.json')
    out=[]
    for base,run,identity in [(S1,'stage1',object_hash(packet)),(ARCHIVE,'screen',packet['archive_identity'])]:
        indexes=[]
        for name in ('manifest.json','requests.json'):
            p=base/name
            require(sha(p)==packet['launch_files'][str(p)],'Archive file changed')
            indexes.append(read(p))
        out.append((base/run,identity,*indexes))
    return out

def request_key(stage,k,cell,view_digest):
    return ('control' if stage=='g8' else 'mixed',int(k),cell['hash'],cell['tokens'],view_digest)

@lru_cache(1)
def archive_index():
    index={}
    for run,identity,old,req in archives():
        for u,arms in req.items():
            for src,cells in arms.items():
                if src=='R8' or src.endswith('-control'):
                    stage='g8'
                elif src.endswith('-mixed'):
                    stage='open'
                else:
                    continue
                view=old['questions'][u]['views'][src]
                action=object_hash(view)
                for k,cell in cells.items():
                    key=request_key(stage,k,cell,action)
                    index.setdefault(key,(run,identity,u,src))
    return index

def archive_ref(u,a,k,plan,cell):
    q=plan['questions'][u]
    v=q['views'][a]
    key=request_key('g8' if a=='G8' else 'open',k,cell,object_hash(v))
    source=archive_index().get(key)
    if source is None:
        return None
    run,identity,owner,src=source
    r=records.load(run,identity,src,owner,k,len(q['row']['options']))
    require(r['request_sha256']==cell['hash'] and r['tokens']==cell['tokens']
            and r['visual_tokens']==v['visual_tokens'] and r['counts']==v['counts'],'Stale archive receipt')
    return str(records.path(run,src,owner,k)),r

def prepare_g8():
    plan=open_plan()
    cells=requests_for('g8',plan)
    run=ART/'g8'
    locked_json(run/'manifest.json',plan)
    locked_json(run/'requests.json',cells)
    hits=sum(archive_ref(u,'G8',int(k),plan,c) is not None for u,r in cells.items() for k,c in r['G8'].items())
    total=sum(len(r['G8']) for r in cells.values())
    locked_json(run/'accounting.json',dict(requests=total,archive=hits,new=total-hits))
    print('G8',total,hits,total-hits,flush=True)

if __name__=='__main__':
    from shared import cpu_only
    cpu_only()
    from access_b import install
    install()
    prepare_g8()
