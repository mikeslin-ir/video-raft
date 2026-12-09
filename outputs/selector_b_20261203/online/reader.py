"""Produce scoreable views, verify identical receipts, and shard the remaining work."""
from pathlib import Path
from paths_b import ART, archived_input, check_open, locked_json, object_hash, read, require, save, sha
import density
import records
from dispatch import queue, recovered, verified
from inventory import render_clip
from launch import jobs
from paths_b import ART, archived_input, check_open, locked_json, object_hash, read, require, save, sha
from reader_plan import request_key, requests_for, train_plan
from readout import collect
from online.freeze import LEDGER
from online.policy import alternatives, select_swap
import torch

def train_views(block, policy):
    catalog = read(ART/'catalog.json')
    rows = read(ART/'train.json')
    menus = {u:dict(arms) for u,arms in policy['draws'].items()}
    matched = {}
    for u,probe in block['probes'].items():
        row = rows[u]
        ids = row['ids']
        anchor,keep,candidates = alternatives(u,row,torch.tensor(policy['old'][u],dtype=torch.float64),probe)
        clips = {c:render_clip(catalog[c]) for c in ids}
        ceiling = density.make_view(clips,ids[:8],'control')['visual_tokens']
        def render(pair):
            return density.make_view(clips,[ids[j] for j in pair],'mixed',ceiling)
        swap,matched[u] = select_swap(render(anchor),ids[keep],candidates,render)
        menus[u].update(anchor=anchor,swap=swap)
    return menus,matched,train_plan(menus)

def open_views(actions, geometry):
    require(geometry in ('mixed','k4'), 'Unknown open geometry')
    k = 4 if geometry=='k4' else 2
    old = archived_input('manifest.json')
    check_open(old['questions'])
    pools = read(ART/'open.json')
    require(actions and all(p.keys()==old['questions'].keys()==pools.keys() for p in actions.values()),
            'Only complete pinned open rankings can be rendered')
    catalog = read(ART/'catalog.json')
    density.DENSITIES['k4'] = (6,262144)
    questions,clips = {},{}
    for u,q in old['questions'].items():
        ids = pools[u]['ids']
        views = {}
        for a,ranking in actions.items():
            selected = ranking[u]
            require(len(selected)==len(set(selected))==min(k,len(ids)) and
                    all(type(j) is int and 0<=j<len(ids) for j in selected),'Invalid open selection')
            cids = [ids[i] for i in sorted(selected)]
            for c in cids:
                if c not in clips:
                    clips[c] = old['clips'][c] if c in old['clips'] else render_clip(catalog[c])
                require(clips[c]['video_id']==q['row']['video_id'],'Wrong open video')
            views[a] = density.make_view(clips,cids,geometry,q['views']['R8']['visual_tokens'])
        questions[u] = dict(row=q['row'],views=views)
    return dict(questions=questions,clips=clips)

def packet_inputs(run):
    packet = read(run/'freeze.json')
    require(packet['registration']==sha(ART/'freeze.json'), 'Reader parent')
    if 'amendment' in packet:
        require(packet['amendment']==sha(LEDGER), 'Reader amendment')
    for name,h in packet['files'].items():
        require(sha(Path(name))==h, 'Reader input drift: '+name)
    return packet

def reuse_prior(run, identity, plan, cells, sources):
    wanted = {}
    def key(u,a,k,v,c):
        return (u,*request_key('open',k,c,object_hash(v)))
    for u,arms in cells.items():
        for a,ks in arms.items():
            for k,c in ks.items():
                if not records.path(run,a,u,int(k)).exists():
                    v = plan['questions'][u]['views'][a]
                    wanted.setdefault(key(u,a,k,v,c),[]).append((u,a,int(k),v,c))
    count = 0
    for source in sources:
        packet = packet_inputs(source)
        require(packet['density']=='mixed', 'Incompatible source cap')
        src_id = object_hash(packet)
        src_plan = read(source/'manifest.json')
        for u,arms in read(source/'requests.json').items():
            if u not in cells:
                continue
            for a,ks in arms.items():
                v = src_plan['questions'][u]['views'][a]
                for k,c in ks.items():
                    dests = wanted.pop(key(u,a,k,v,c),[])
                    if dests:
                        rec = records.load(source,src_id,a,u,int(k),len(plan['questions'][u]['row']['options']))
                        require(rec['tokens']==c['tokens'] and rec['request_sha256']==c['hash'] and
                                rec['counts']==v['counts'] and rec['visual_tokens']==v['visual_tokens'],
                                'Prior receipt drift')
                        origin = str(records.path(source,a,u,int(k)))+'/'+object_hash(rec)
                        for owner,arm,shift,view,cell in dests:
                            recovered(run,identity,owner,shift,arm,origin,cell,view,rec['aligned'])
                            count += 1
    return count

def score(run, plan, selection, mode, geometry, sources=()):
    from online.worker import launch_workers
    locked_json(run/'manifest.json',plan)
    request_path = run/'requests.json'
    if request_path.exists() and (run/'freeze.json').exists():
        packet_inputs(run)
        cells = read(request_path)
    else:
        cells = requests_for(mode,plan)
        locked_json(request_path,cells)
    packet = dict(stage='reader',density=geometry,mode=mode,registration=sha(ART/'freeze.json'),
                  amendment=sha(LEDGER),files={str(p):sha(p) for p in (run/'manifest.json',request_path,selection)})
    locked_json(run/'freeze.json',packet)
    identity = object_hash(packet)
    reused = reuse_prior(run,identity,plan,cells,sources)
    # The original planner consults open archives only for mixed, full-rotation actions.
    work,counts = jobs('open' if mode=='open' and geometry=='mixed' else 'signal',
                       run,identity,plan,cells)
    loads = queue(run,'reader',work)
    save(run/'schedule.json',dict(remaining=counts,prior_recovered_this_launch=reused,shard_loads=loads))
    print(run.relative_to(ART),counts,'prior recovered',reused,'shards',loads,flush=True)
    if work:
        launch_workers('reader',run)
    return collect(run,plan,cells,identity,mode)

def acquisition(root, block):
    target = root/'acquired.json'
    policy_path = root/'policy.json'
    if target.exists():
        data = read(target)
        require(data['policy']==sha(policy_path) and data['reader']==sha(root/'reader/freeze.json')
                and data['digest']==object_hash(data['rows']), 'Acquisition provenance')
        return data
    menus,matched,plan = train_views(block,read(policy_path))
    selection = root/'menus.json'
    locked_json(selection,dict(policy=sha(policy_path),menus=menus,matched=matched))
    scores = score(root/'reader',plan,selection,'signal','mixed',[ART/'signal'])
    rows = {u:dict(menu=menus[u],scores=scores[u],matched=matched.get(u,False)) for u in menus}
    all_scores = [s for row in scores.values() for s in row.values()]
    rotations = 2*len(all_scores)
    counts = dict(questions=len(rows),draws=4*len(rows),probes=len(matched),matched_swaps=sum(matched.values()),
                  shift_requests=rotations,reader_gpu_seconds=sum(s['forward_seconds'] for s in all_scores),
                  mean_visual_tokens=sum(s['visual'] for s in all_scores)/len(all_scores),
                  mean_total_tokens=sum(s['total'] for s in all_scores)/len(all_scores))
    result = dict(accounting=counts,policy=sha(policy_path),reader=sha(root/'reader/freeze.json'),rows=rows,digest=object_hash(rows))
    locked_json(target,result)
    return result
