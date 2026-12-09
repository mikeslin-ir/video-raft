"""Authenticated historical request indexes; reward access is a separate operation."""
from collections import defaultdict
from common_v4 import *
from dispatch import verified
from scoring import teacher
from reader_plan import request_key

def source(run):
    packet=read(run/'freeze.json')
    require(packet['density']=='mixed','Wrong geometry')
    if run==U/'mixed/audit':
        require(packet['stage']=='audit' and packet['files'][str(CFG)]==sha(CFG),'U repeat reader identity')
    elif run==PILOT:
        require(sha(run/'freeze.json')==old.PINS[run/'freeze.json'] and packet['stage']=='pilot'
                and packet['files'][str(CFG)]==sha(CFG),'U reader identity')
    elif run.is_relative_to(B):
        require(packet['registration']==sha(B/'freeze.json'),'B reader registration')
        if 'amendment' in packet:
            require(packet['amendment']==sha(B/'online-freeze.json'),'Stale online acquisition')
    else:
        require(run.is_relative_to(ROOT) and packet['registration']==experiment_id(),
                'Invalid v4 reader parent')
    for name in ('manifest.json','requests.json'):
        p=run/name
        require(packet['files'][str(p)]==sha(p),'Reader index drift '+str(p))
    return object_hash(packet),read(run/'manifest.json'),read(run/'requests.json')

def retained_views(plan,view,pair):
    result={}
    start=0
    for slot,(rank,cid,indices) in enumerate(zip(pair,view['clips'],view['indices'],strict=True)):
        frames=[plan['clips'][cid]['frame_files'][j] for j in indices]
        end=start+len(frames)
        result[rank]=object_hash([slot,frames,view['grids'][start:end]])
        start=end
    require(start==len(view['grids']),'Grid/frame alignment')
    return result

def shift_signature(shifts,cells,view):
    require(set(cells)==set(map(str,shifts)),'Missing or extra training rotations')
    return [request_key('signal',k,cells[str(k)],object_hash(view)) for k in shifts]

def historical(allowed,rows,views=None,observe=None,signatures=None):
    """Validate both underlying shift receipts; look at rewards only for allowed questions."""
    rewards=defaultdict(dict)
    signatures={} if signatures is None else signatures
    pilot=old.pinned(PILOT/'menu.json')
    for run in HISTORY:
        identity,plan,cells=source(run)
        require(cells.keys()==plan['questions'].keys(),'Historical question census')
        for u in sorted(allowed & cells.keys()):
            q=plan['questions'][u]
            row=q['row']
            r=rows[u]
            ks=[0,r['n']//2]
            require((u,r['video'],r['n'])==(row['uid'],row['video_id'],len(row['options'])),'Question drift')
            require(q['views'].keys()==cells[u].keys(),'Historical arm census')
            for arm in sorted(cells[u]):
                view=q['views'][arm]
                pair=tuple(r['ids'].index(c) for c in view['clips'])
                require(len(pair)==2 and pair[0]<pair[1] and set(cells[u][arm])==set(map(str,ks)),
                        'Wrong pair or training rotations')
                signature=shift_signature(ks,cells[u][arm],view)
                require(signatures.setdefault((u,pair),signature)==signature,'Incompatible historical request')
                receipts=[verified(run,identity,u,k,arm,plan,cells) for k in ks]
                require(all(v['counts']==view['counts'] for v in receipts),'Geometry receipt mismatch')
                reward=teacher(row,receipts,ks)['gold_logp']
                if run==PILOT:
                    require(tuple(pilot[u]['pairs'][arm])==pair,'Pilot menu discrepancy')
                require(rewards[u].setdefault(pair,reward)==reward,'Inconsistent duplicate reward')
                if views is not None:
                    retained=retained_views(plan,view,pair)
                    require(views.setdefault(u,{}).setdefault(pair,retained)==retained,'Ordered frame identity')
                if observe is not None:
                    observe(run,u,arm,row,pair,receipts,reward,view)
    return dict(rewards)

def merged_labels(allowed,rows,acquisitions,verify_history=None):
    views={}
    signatures={}
    rewards=historical(allowed,rows,views,signatures=signatures)
    if verify_history:
        verify_history(rewards,views)
    for run in acquisitions:
        acquired=load_commit(run/'labels.json')
        picks=load_commit(run/'selection.json')['pairs']
        require(acquired['selection']==sha(run/'selection.json') and acquired['reader']==sha(run/'reader/freeze.json'),
                'Acquisition drift')
        _,plan,cells=source(run/'reader')
        for u in allowed & picks.keys():
            for arm,pair in picks[u].items():
                key=tuple(rows[u]['ids'].index(c) for c in pair)
                reward=acquired['scores'][u][arm]['gold_logp']
                view=plan['questions'][u]['views'][arm]
                require(view['clips']==list(pair),'Acquired selection/render mismatch')
                signature=shift_signature([0,rows[u]['n']//2],cells[u][arm],view)
                require(signatures.setdefault((u,key),signature)==signature,'Conflicting acquired shift request')
                retained=retained_views(plan,view,key)
                require(views.setdefault(u,{}).setdefault(key,retained)==retained,'Conflicting acquired render')
                require(rewards.setdefault(u,{}).setdefault(key,reward)==reward,'Conflicting acquired reward')
    return rewards,views
