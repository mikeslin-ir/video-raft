"""Bind a frozen menu to canonical Stage-1 pixels, production rotations and request identities."""
from functools import lru_cache
import json
from study import *
import density as renderer
from prepare import processor, solver_files, fingerprint_image
from pilot_common import sha_bytes
from stage0_vendor.options import label_ids
from features_u import Bank, e1_scores, alternatives
from menus import census, menu
from utility import Utility, best
import torch

def models(density,phase,names):
    selector_freeze(density,phase)
    result = {}
    for name in names:
        model = Utility(name)
        model.load_state_dict(torch.load(ART/density/phase/(name+'.pt'),weights_only=True,map_location='cpu'))
        result[name] = model.eval()
    return result

def holdout():
    path = SCREEN_ART/'split.json'
    require((SCREEN_ART/'split.json.sha256').read_text().split()[0]==sha(path),'Stage-4 split digest mismatch')
    videos = set(read(path)['holdout']['videos'])
    rows = {u:v for u,v in indexed(SPLIT/'val.jsonl') if v in videos}
    require(len(rows)==230 and len(videos)==59,'Wrong validation holdout')
    return rows

def expansion_action(m,proposal):
    m['proposal'] = proposal
    if proposal not in m['pairs'].values():
        m['pairs']['XY'] = proposal

def definitions(density,stage):
    pop = read(ART/'population.json')
    if stage in ('pilot','audit'):
        saved = read(ART/'pilot-menus.json')
        return {u:saved[u] for u in pop[stage]}
    if stage=='expand':
        gate = read(ART/density/'pilot-gates.json')
        require(gate['pass'],'Pilot gates have not passed')
        model = models(density,'pilot',['main'])['main']
        bank,rows = Bank('train'),census()
        picked = {}
        for i,u in enumerate(pop['expand']):
            r,f = rows[u],bank.get(u)
            require(r['ids']==bank.ids(u),'Expansion rank alignment')
            m = menu(u,r,alternatives(f),i)
            if u in pop['replace']:
                expansion_action(m,best(model,f))
            picked[u] = m
        return picked
    require(stage=='val4','Unknown stage')
    fitted = models(density,'final',['main','masked'])
    require(read(ART/density/'confirmation-gates.json')['pass'],'Confirmation gate has not passed')
    population = holdout()
    bank = Bank('val')
    e1 = e1_scores(bank,list(population))
    result = {}
    for u,v in population.items():
        f = bank.get(u)
        pair = best(fitted['main'],f)
        result[u] = dict(video=v,ids=bank.ids(u),n=(len(f['sig'])-1)//2,
            pairs=dict(U=pair,R2=[0,1],E1=e1[u],masked=best(fitted['masked'],f),U6=pair))
    return result

def schedule_shifts(stage,n,arm):
    two = [0,n//2]
    if stage=='val4':
        return shifts(n)
    if stage=='audit' and arm in ARMS:
        return [k for k in shifts(n) if k not in two]
    return two

def singleton(clips,cid,density,ceiling):
    paths = clips[cid]['frame_files']
    indices = renderer.sample([len(paths)],30,False)
    chosen = [paths[i] for i in indices[0]]
    counts = [len(chosen)]
    grids = renderer.allocate(chosen,counts,renderer.DENSITIES[density][1],ceiling)
    return dict(clips=[cid],indices=indices,counts=counts,grids=list(map(list,grids)),visual_tokens=renderer.tokens(grids))

def make_plan(density,stage,menus):
    if stage=='val4':
        selector_freeze(density,'final')
    split = 'val' if stage=='val4' else 'train'
    allowed = {v for v,s in read(SPLIT/'splits.json')['video_to_split'].items() if s==split}
    videos = {r['video'] for r in menus.values()}
    require(videos<=allowed,'Question crosses split')
    wanted = {cid for m in menus.values() for cid in m['ids']}
    clips = {}
    with POOL.open('rb') as f:
        for line in f:
            cid = line.split(b'"',4)[3].decode()
            if cid in wanted:
                c = json.loads(line)
                clips[cid] = {k:c[k] for k in ('clip_id','video_id','caption','timestamp','start_time','end_time','source_id','frame_files') if k in c}
    require(clips.keys()==wanted,'Missing catalog clip')
    plan = {}
    used = set()
    for r in indexed(SPLIT/'inputs'/f'{split}-top8.jsonl',videos):
        u = r['uid']
        if u not in menus:
            continue
        m = menus[u]
        ids = m['ids']
        require(m['video']==r['video_id'] and all(clips[c]['video_id']==r['video_id'] for c in ids)
                and ids[:8]==[c['clip_id'] for c in r['evidence']] and len(r['options'])==m['n'],'Source mismatch')
        ref = renderer.make_view(clips,ids[:8],'control')
        require(all([clips[c]['frame_files'][i] for i in ix]==ev['frame_paths']
                    for c,ix,ev in zip(ref['clips'],ref['indices'],r['evidence'],strict=True)),'R8 frame parity')
        ceiling = ref['visual_tokens']
        actions = dict(m['pairs'])
        if stage=='audit':
            actions.update({k:[j] for k,j in m['members'].items()})
        views = {}
        for a,p in actions.items():
            require(p==sorted(set(p)),'Noncanonical action')
            selected = [ids[j] for j in p]
            views[a] = singleton(clips,selected[0],density,ceiling) if len(p)==1 else renderer.make_view(
                clips,selected,'control' if a=='U6' else density,ceiling)
            used.update(selected)
        keys = ('uid','video_id','question','options','answer','retriever','question_type')
        plan[u] = dict(row={k:r[k] for k in keys},ids=ids,ceiling=ceiling,views=views,pairs=actions)
    require(plan.keys()==menus.keys(),'Incomplete plan')
    return dict(stage=stage,density=density,questions=plan,clips={c:clips[c] for c in sorted(used)})

def request_index(plan,proc):
    signature = lru_cache(maxsize=65536)(fingerprint_image)
    out = {}
    for u,q in plan['questions'].items():
        actions = out[u] = {}
        ids = label_ids(proc.tokenizer,sorted(q['row']['options']))
        for arm,view in q['views'].items():
            row = renderer.evidence(plan,u,arm)
            images = [signature(t) for t in renderer.path_grids(row,view)]
            cells = actions[arm] = {}
            ks = schedule_shifts(plan['stage'],len(ids),arm)
            for k,text in renderer.prompts(proc,row):
                if k in ks:
                    key = object_hash(dict(prompt=sha_bytes(text.encode()),images=images,label_ids=ids))
                    length = len(proc.tokenizer(text).input_ids)+view['visual_tokens']-len(images)
                    cells[str(k)] = dict(hash=key,tokens=length)
            require(list(map(int,cells))==ks,'Shift schedule mismatch')
    return out

def prepare_run(density,stage):
    from shared import STAGE0,PILOT
    rules()
    run = run_dir(density,stage)
    run.mkdir(exist_ok=True,parents=True)
    if stage=='val4':
        selector_freeze(density,'final')
    if (run/'freeze.json').exists():
        return verify_files(read(run/'freeze.json'))
    pins = feature_pins()
    for p,h in pins.items():
        require(sha(Path(p))==h,f'Feature source changed {p}')
    selection = definitions(density,stage)
    locked_json(run/'menu.json',selection)
    plan = make_plan(density,stage,selection)
    locked_json(run/'manifest.json',plan)
    locked_json(run/'requests.json',request_index(plan,processor()))
    paths = [*solver_files(),*STAGE0.glob('*.py'),*PILOT.rglob('*.py'),*SCREEN.glob('*.py'),
             *HERE.glob('*.py'),*HERE.glob('launch_*.sh'),ART/'population.json',ART/'rules.json',
             ART/'rules.json.sha256',run/'menu.json',run/'manifest.json',run/'requests.json',
             SCREEN_ART/'screen/metrics.json']
    if stage in ('pilot','audit'):
        paths.append(ART/'pilot-menus.json')
    else:
        phase = 'pilot' if stage=='expand' else 'final'
        paths.append(ART/density/(phase+'-freeze.json'))
    packet = dict(stage=stage,density=density,files=pins | {str(p):sha(p) for p in sorted(set(paths))})
    locked_json(run/'freeze.json',packet)
    return object_hash(packet)
