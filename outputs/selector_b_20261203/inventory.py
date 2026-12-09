"""Build only from train and the Stage-1 open UID/candidate export."""
from collections import defaultdict
import json
import numpy as np
import torch
from paths_b import *
from features_u import parsed, ro
from utils.frame_preparation import _stamp

def pools():
    bank=torch.load(TRAIN,weights_only=True,map_location='cpu',mmap=True)
    with (SPLIT/'inputs/train-top8.jsonl').open() as f:
        rows={r['uid']:r for r in map(json.loads,f)}
    ix={u:i for i,u in enumerate(bank['uids'])}
    require(len(rows)==3229 and rows.keys()==ix.keys(),'Train census')
    train={}
    for u,r in rows.items():
        i=ix[u]
        ids=bank['ids'][i]
        gold=bank['gold'][i,:len(ids)].nonzero().flatten().tolist()
        require(ids[:8]==[c['clip_id'] for c in r['evidence']] and
                {ids[j] for j in gold}==set(ids)&set(r['gold_evidence_ids']),'Train ranks / clues')
        train[u]=dict(video=r['video_id'],ids=ids,gold=gold,n=len(r['options']))
    require(sum(bool(r['gold']) for r in train.values())==2983,'Positive census')
    manifest=archived_input('manifest.json')
    check_open(manifest['questions'])
    require(sha(S1/'open-features.npz')==OPEN_FEATURES_SHA,'Stage-1 export')
    with np.load(S1/'open-features.npz') as arr:
        opened={u:dict(video=manifest['questions'][u]['row']['video_id'],ids=[c for c in ids if c])
                for u,ids in zip(arr['uids'].tolist(),arr['ids'].tolist(),strict=True)}
    require(opened.keys()==manifest['questions'].keys() and rows.keys().isdisjoint(opened),'Population overlap')
    return train,opened,{**rows,**{u:q['row'] for u,q in manifest['questions'].items()}}

def clip_catalog(train,opened):
    by_video=defaultdict(set)
    for r in [*train.values(),*opened.values()]:
        by_video[r['video']].update(r['ids'])
    clips={}
    counts={}
    for v,ids in sorted(by_video.items()):
        folder=MEM/'frames'/v
        marker=read(folder/'.complete.json')
        require(marker['sampling_fps']==1 and marker['clip_len']==30,'Unexpected source extraction')
        captions=read(MEM/'caption_repair/captions_repaired'/(v+'.json'))
        for c in captions:
            cid=c['clip_id']
            if cid not in ids:
                continue
            start=30*int(cid.rsplit('_',1)[1])
            end=min(start+30,marker['duration'])
            root=folder/(v+'_'+_stamp(start,True))
            require(Path(c['frame_path'])==root and cid.startswith(v+'_clip_'),'Wrong frame path')
            count=min(start+30,marker['sampling_stop'])-start
            require(1<=count<=30 and cid not in clips,'Invalid frame inventory')
            clips[cid]=dict(video_id=v,clip_id=cid,caption=c['text'],start_time=float(start),end_time=float(end),
                            timestamp=_stamp(start)+'-'+_stamp(end),count=count)
            expected={Path(p).name for p in paths(clips[cid])}
            actual={name for name in os.listdir(root) if name.endswith('.jpg') and not name.endswith('.tmp.jpg')}
            require(actual==expected,'Native JPEG inventory differs '+cid)
            counts[v]=counts.get(v,0)+count
        require(ids<=clips.keys(),'Missing clip in individual video '+v)
    return clips

def paths(c):
    v=c['video_id']
    t=int(c['start_time'])
    folder=MEM/'frames'/v/(v+'_'+_stamp(t,True))
    return [str(folder/(v+'_'+_stamp(t+j,True)+'.jpg')) for j in range(c['count'])]

def render_clip(c):
    return {**{k:v for k,v in c.items() if k!='count'},'frame_files':paths(c)}

def text_export(rows):
    # Exact unique text-index seeks from authorized row contents; no split-wide refs query.
    cache=BASE/'peroption_20261130'
    from access_b import keyed_text_connection
    def connection(name):
        path=cache/(name+'.sqlite')
        with keyed_text_connection(path):
            return ro(path)
    refs=connection('texts')
    enc=[connection(n) for n in ('siglip','qwen')]
    values=[[],[]]
    index={}
    mapping={}
    for u,r in sorted(rows.items()):
        parts=parsed(r)[:1+len(r['options'])]
        ids=[]
        for part in parts:
            if part not in index:
                idx,=refs.execute("select id from texts where role='query' and text=?",(part,)).fetchone()
                index[part]=len(index)
                for db,vec,w in zip(enc,values,(1152,2560)):
                    blob,=db.execute('select vec from vectors where id=?',(idx,)).fetchone()
                    x=np.frombuffer(blob,'<f2')
                    require(x.shape==(w,) and np.isfinite(x).all(),'Missing cached vector')
                    vec.append(x)
            ids.append(index[part])
        mapping[u]=ids
    write_binary(ART/'queries.npz',lambda f:np.savez(f,sig=np.stack(values[0]),qwen=np.stack(values[1])))
    locked_json(ART/'query-index.json',mapping)

def build():
    train,opened,rows=pools()
    for name,obj in [('train',train),('open',opened)]:
        locked_json(ART/(name+'.json'),obj)
    clips=clip_catalog(train,opened)
    prior=pinned(S1/'freeze.json')
    require(sha(S1/'manifest.json')==prior['launch_files'][str(S1/'manifest.json')],'Stage-1 manifest')
    for cid,c in read(S1/'manifest.json')['clips'].items():
        require(render_clip(clips[cid])==c,'Render catalog differs '+cid)
    counts={}
    for name,pool in [('train',train),('open',opened)]:
        ids={c for r in pool.values() for c in r['ids']}
        counts[name]=dict(questions=len(pool),videos=len({r['video'] for r in pool.values()}),clips=len(ids),
                          unique_frames=sum(clips[c]['count'] for c in ids),
                          frame_slots=sum(clips[c]['count'] for r in pool.values() for c in r['ids']))
    require(counts['train']['videos']==830 and counts['open']['videos']==60,'Video census')
    locked_json(ART/'catalog.json',clips)
    locked_json(ART/'frame-counts.json',counts)
    pilot_labels(train)
    print(counts,flush=True)
    text_export(rows)
    # Sample exactly the native train globals the two workers must reproduce.
    ref=ro(BASE/'frame_selector_20261127/siglip/features/train.sqlite')
    sample={}
    for card,v in zip((2,3),sorted({r['video'] for r in train.values()})[:2]):
        names=[p for cid,c in sorted(clips.items()) if c['video_id']==v for p in paths(c)][:128]
        sample[f'paths{card}']=np.asarray(names)
        sample[f'globals{card}']=np.stack([np.frombuffer(ref.execute(
            'select vec from images where id=?',(p,)).fetchone()[0],'<f2') for p in names[::16]])
    write_binary(ART/'reference-globals.npz',lambda f:np.savez(f,**sample))

if __name__=='__main__':
    from shared import cpu_only
    cpu_only()
    from access_b import install
    install()
    build()
