"""CPU-only density renders. An archived score is resolved only during a gated run."""
from s7 import *
from collections import Counter
from contextlib import closing
from functools import lru_cache
import sqlite3

def manifest(rows, ranks, clips, selected=None):
    density = use_density()
    questions = {}
    used = set()
    for u,row in rows.items():
        ids = [c['clip_id'] for c in ranks[u]]
        control = density.make_view(clips,ids[:8],'control')
        views = dict(R8=control)
        views['R2-mixed'] = density.make_view(clips,ids[:2],'mixed',control['visual_tokens'])
        if selected is not None:
            pair = selected[u]
            check(len(pair)==2 and sorted(set(pair),key=ids.index)==pair,'Invalid display pair')
            views['S1-mixed'] = (views['R2-mixed'] if pair==ids[:2] else
                                 density.make_view(clips,pair,'mixed',control['visual_tokens']))
        for view in views.values():
            used.update(view['clips'])
        questions[u] = dict(row=row,views=views)
    return dict(questions=questions, clips={c:clips[c] for c in sorted(used)})

def prompts(proc,row):
    # The historical rotation helper also rotates a target field. This constant
    # satisfies that interface. The target never enters the chat template.
    return use_density().prompts(proc,dict(row,answer=min(row['options'])))

def requests(plan):
    density = use_density()
    from prepare import processor,fingerprint_image
    from pilot_common import sha_bytes
    from stage0_vendor.options import label_ids
    from concurrent.futures import ThreadPoolExecutor
    proc = processor()
    tasks = set()
    for u,q in plan['questions'].items():
        for arm,v in q['views'].items():
            tasks.update(density.path_grids(density.evidence(plan,u,arm),v))
    tasks = sorted(tasks)
    # Cache by source version and target grid. Workers independently fingerprint
    # the rendered bytes before every new forward.
    ART.mkdir(parents=True,exist_ok=True)
    signatures = {}
    with closing(sqlite3.connect(ART/'pixels.sqlite',timeout=120)) as db:
        db.execute('create table if not exists images(path text,w int,h int,stamp text,signature text,primary key(path,w,h))')
        pending = []
        for p,(w,h) in tasks:
            st = os.stat(p)
            stamp = f'{st.st_dev}/{st.st_ino}/{st.st_ctime_ns}/{st.st_size}'
            rec = db.execute('select signature from images where path=? and w=? and h=? and stamp=?',(p,w,h,stamp)).fetchone()
            if rec:
                signatures[p,(w,h)] = json.loads(rec[0])
            else:
                pending.append(((p,(w,h)),stamp))
        print(f'{len(tasks)} distinct JPEG/grid pairs, rendering {len(pending)} on CPU',flush=True)
        with ThreadPoolExecutor(8) as pool:
            for start in range(0,len(pending),512):
                batch = pending[start:start+512]
                sigs = pool.map(fingerprint_image,[t for t,_ in batch])
                with db:
                    for ((p,(w,h)),stamp),sig in zip(batch,sigs):
                        signatures[p,(w,h)] = sig
                        db.execute('insert or replace into images values(?,?,?,?,?)',(p,w,h,stamp,json.dumps(sig)))
    result = {}
    for u,q in plan['questions'].items():
        cells = result[u] = {}
        ids = label_ids(proc.tokenizer,sorted(q['row']['options']))
        for arm,v in q['views'].items():
            if arm=='S1-mixed' and v==q['views']['R2-mixed']:
                cells[arm] = cells['R2-mixed']
                continue
            row = density.evidence(plan,u,arm)
            images = [signatures[t] for t in density.path_grids(row,v)]
            cells[arm] = {str(k): dict(hash=key(dict(prompt=sha_bytes(text.encode()),images=images,label_ids=ids)),
                                       tokens=len(proc.tokenizer(text).input_ids)+v['visual_tokens']-len(images))
                          for k,text in prompts(proc,row)}
    return result

OLD = BASE/'stage0v3_20261202'
def archive_refs(stage,req):
    if stage!='sealed':
        return {}
    # Project request metadata only. Validate checksummed score payloads at reuse.
    identity = key(read(OLD/'freeze.json'))
    refs = {}
    for u,cells in req.items():
        for k,cell in cells['R8'].items():
            path = OLD/'study/scores/FULL'/u/(k+'.json')
            if not path.is_file():
                continue
            with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
                def field(name):
                    found = re.search(rb'"'+name+rb'": "([a-f0-9]{64})"',m)
                    return found[1].decode() if found else None
                if field(b'freeze')==identity and field(b'request_sha256')==cell['hash']:
                    refs[cell['hash']] = [u,int(k),field(b'sha256')]
    return refs

def accounting(req,refs):
    # Baselines receive ownership of a shared fingerprint for cost attribution.
    owned = set(refs)
    counts = {}
    for arm in ('R2-mixed','R8','S1-mixed'):
        hashes = {c['hash'] for cells in req.values() for c in cells.get(arm,{}).values()}
        if hashes:
            counts[arm] = dict(distinct=len(hashes),archive=len(hashes & refs.keys()),new=len(hashes-owned))
            owned.update(hashes)
    return counts

def prepare_stage(stage,rows,ranks,clips,selected):
    root = ART/stage
    name = 'baseline-' if selected is None else ''
    plan = manifest(rows,ranks,clips,selected)
    commit(root/(name+'manifest.json'),plan)
    req = requests(plan)
    commit(root/(name+'requests.json'),req)
    refs = archive_refs(stage,req)
    commit(root/(name+'archives.json'),refs)
    return accounting(req,refs)
