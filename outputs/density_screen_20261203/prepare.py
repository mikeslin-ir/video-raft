"""CPU preparation. Freeze the split before opening question-bearing sources."""
import json
import mmap
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from shared import *
from split import freeze_split, indexed, locked_json
from density import *
from scripts.construct_evidence import gold_ids
from stage0_vendor.options import label_ids
from pilot_common import sha_bytes
from protocol import sidecars
import records

RULES = dict(selection_source='G', minimum_net=3, minimum_mean_gold_logp_change_exclusive=0,
    priority=['frames','mixed','pixels'],fallback='control',densities={k:list(v) for k,v in DENSITIES.items()},
    split='density42/ SHA256 even screen; odd sealed; zero-based',
    sources='retrieval top two; gold_ids positive intersection / half-open point, top32 retrieval fill and display',
    sampler='endpoint-inclusive floor; spill for frames and mixed only; pixels shares control timestamps',
    grid='Qwen smart_resize; native floor32; common 1024-pixel steps; next step in five-bit reversed index then clip order',
    ceiling='actual archived R8 x 6 JPEG grids, same UID',rotation='production shifts; mean aligned log probabilities, first sorted label wins ties; renormalize then take gold log p',
    bootstrap=dict(draws=5000,seed=42,unit='sorted videos with replacement; paired question-weighted percentile 95%'),
    cluster_test='two-sided paired video sign-flip of net correct; exact up to 16 nonzero videos, otherwise 50000 draws seed 42 with add-one p; Holm across three G contrasts, alpha 0.05',
    slices='R and G by question type, domain, differing pairs; descriptive only',
    timing='first 32 screen questions in published val-top8 order, all shifts, both cards share each shape')

def rows_by_uid(path, videos):
    rows = list(indexed(path, videos))
    result = {r['uid']:r for r in rows}
    require(len(result)==len(rows)==231, f'Incomplete screen {path}')
    return result

def sources(videos):
    rows = rows_by_uid(SPLIT/'inputs/val-top8.jsonl', videos)
    meta = rows_by_uid(SPLIT/'val.jsonl', videos)
    ranks = rows_by_uid(SPLIT/'inputs/val-top32.jsonl', videos)
    require(rows.keys()==meta.keys()==ranks.keys(), 'Screen input populations differ')
    wanted = {c['clip_id'] for r in ranks.values() for c in r['candidates']}
    clips = {}
    with POOL.open('rb') as f:
        for line in f:
            cid = line.split(b'"',4)[3].decode()
            if cid in wanted:
                c = json.loads(line)
                clips[cid] = {k:c[k] for k in ('clip_id','video_id','caption','timestamp','start_time','end_time','frame_files','source_id') if k in c}
    require(clips.keys()==wanted, 'Catalog missing candidates')
    # Only the clips section of the secondary manifest contains JPEG paths.
    # Never deserialize its entries (they contain full validation questions).
    with FRAMES.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        boundary = m.find(b', "entries":')
        require(boundary>0, 'Unknown frame manifest layout')
        catalog = json.loads(m[:boundary]+b'}')['clips']
    for cid,c in clips.items():
        require(c['video_id'] in videos and catalog[cid]['paths']==c['frame_files'], 'Frame catalog mismatch')
    questions = {}
    used = set()
    for u,r in rows.items():
        ranked = ranks[u]['candidates']
        ids = [c['clip_id'] for c in ranked]
        require(ids[:8]==[c['clip_id'] for c in r['evidence']] and len(set(ids))==len(ids)
                and [c['rank'] for c in ranked]==list(range(1,len(ids)+1)), 'Retrieval order drift')
        require(all(clips[c]['video_id']==r['video_id'] for c in ids), 'Cross-video clip')
        require(all(meta[u][k]==r[k] for k in ('question','options','answer','clue_intervals','video_id')), 'Metadata drift')
        hit = set(gold_ids(r,[clips[c] for c in ids]))
        require(hit == set(ids).intersection(r['gold_evidence_ids']), 'Clue annotations differ')
        chosen = sorted(sorted(ids,key=lambda c:c not in hit)[:2],key=ids.index)
        ref = make_view(clips, ids[:8], 'control')
        require(all([clips[c]['frame_files'][i] for i in ix]==ev['frame_paths'] for c,ix,ev in
                    zip(ref['clips'],ref['indices'],r['evidence'])), 'Archived R8 frame order')
        views = {'R8':ref}
        for s,pair in [('R',ids[:2]),('G',chosen)]:
            for d in DENSITIES:
                views[s+'-'+d] = make_view(clips,pair,d,ref['visual_tokens'])
        used.update(ids[:8]+chosen)
        row = {k:r[k] for k in ('uid','video_id','question','options','answer','retriever','question_type')}
        questions[u] = dict(row=row,domain=meta[u]['domain'],same_pair=chosen==ids[:2],views=views,
                            G_ranks=[ids.index(c)+1 for c in chosen],clue_ranks=[i for i,c in enumerate(ids,1) if c in hit])
    return dict(questions=questions,clips={c:clips[c] for c in sorted(used)})

def solver_files():
    cfg = read(CFG)
    weight = Path(cfg['adapter'])/'adapter_model.safetensors'
    require(sha(weight)==cfg['adapter_sha256'], 'Frozen adapter mismatch')
    snapshot = Path(cfg['model'])
    require(snapshot.name=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b' and cfg['variant']=='nb-s42', 'Wrong solver')
    files = [CFG,weight,*sidecars()]
    for shard in sorted(set(read(snapshot/'model.safetensors.index.json')['weight_map'].values())):
        path = snapshot/shard
        require(sha(path)==path.resolve().name, 'HF weight differs from content-addressed snapshot')
        files.append(path)
    return files

def processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(read(CFG)['adapter'],local_files_only=True)

def fingerprint_image(task):
    p,dims = task
    im = pixels(p,dims)
    return [im.mode,*im.size,sha_bytes(im.tobytes())]

def request_index(plan,proc):
    all_pixels = set()
    for u,item in plan['questions'].items():
        for a,v in item['views'].items():
            all_pixels.update(path_grids(evidence(plan,u,a),v))
    tasks = sorted(all_pixels)
    with ThreadPoolExecutor(max_workers=8) as threads:
        signatures = dict(zip(tasks,threads.map(fingerprint_image,tasks)))
    requests = {}
    for u,item in plan['questions'].items():
        requests[u] = {}
        ids = label_ids(proc.tokenizer,sorted(item['row']['options']))
        for a,v in item['views'].items():
            if a.startswith('G-') and item['same_pair']:
                require(v==item['views']['R-'+a[2:]], 'Pair alias drift')
                requests[u][a] = requests[u]['R-'+a[2:]]
                continue
            row = evidence(plan,u,a)
            images = [signatures[t] for t in path_grids(row,v)]
            cells = {}
            for k,text in prompts(proc,row):
                key = object_hash(dict(prompt=sha_bytes(text.encode()),images=images,label_ids=ids))
                length = len(proc.tokenizer(text).input_ids)+v['visual_tokens']-len(images)
                cells[str(k)] = dict(hash=key,tokens=length)
            requests[u][a] = cells
    return requests

def reference(plan,requests):
    previous = read(OLD/'freeze.json')
    identity = object_hash(previous)
    # Validate the producer and solver portion of the old freeze, without loading its all-val plan.
    provenance = [name for name,h in previous['files'].items()
                  if (Path(name)==CFG or name.endswith('.py') or Path(name) in sidecars_cached())
                  and sha(Path(name))!=h]
    matched, rerun = {},[]
    for u,item in plan['questions'].items():
        matched[u] = {}
        for k in shifts(len(item['row']['options'])):
            expected = requests[u]['R8'][str(k)]
            try:
                require(not provenance, 'Stage 0 producer/solver provenance mismatch')
                r = records.load(OLD/'study',identity,'FULL',u,k,len(item['row']['options']))
                require(r['request_sha256']==expected['hash'] and r['tokens']==expected['tokens'], 'Request hash or length mismatch')
            except (OSError,ValueError,KeyError,TypeError) as error:
                rerun.append(dict(uid=u,k=k,arm='R8',reason=str(error),expected=expected,producer_drift=provenance))
            else:
                matched[u][str(k)] = dict(aligned=r['aligned'],receipt_sha256=object_hash(r),request_sha256=r['request_sha256'])
    return dict(matched=matched,rerun=rerun,stage0_freeze=identity)

@lru_cache(None)
def sidecars_cached():
    return set(sidecars())

def prepare():
    cpu_only()
    split = freeze_split()
    locked_json(ART/'rules.json',RULES)
    stamp = sha(ART/'rules.json')+'  rules.json\n'
    if (ART/'rules.json.sha256').exists():
        require((ART/'rules.json.sha256').read_text()==stamp,'Rule hash drift')
    else:
        atomic(ART/'rules.json.sha256',stamp)
    print('Split and rules frozen', flush=True)
    plan = sources(set(split['screen']['videos']))
    locked_json(ART/'manifest.json',plan)
    print('Screen arm manifests prepared',flush=True)
    files = solver_files()
    requests = request_index(plan,processor())
    locked_json(ART/'requests.json',requests)
    refs = reference(plan,requests)
    locked_json(ART/'r8-audit.json', refs)
    print('R8 matching shifts',sum(map(len,refs['matched'].values())),'reruns',len(refs['rerun']),flush=True)
    return files

def seal(solver):
    data = [ART/name for name in ('manifest.json','requests.json','r8-audit.json','rules.json',
                                    'rules.json.sha256','split.json','split.json.sha256')]
    local = [p for p in CODE.glob('*.py') if p.name not in ('cpu_tests.py','protect.py')]
    deps = [*STAGE0.glob('*.py'),*PILOT.rglob('*.py'),CODE.parents[1]/'scripts/construct_evidence.py']
    files = sorted(set(data+local+solver+deps+list(CODE.glob('launch_*.sh'))))
    locked_json(ART/'freeze.json',dict(files={str(p):sha(p) for p in files}))

if __name__=='__main__':
    seal(prepare())
