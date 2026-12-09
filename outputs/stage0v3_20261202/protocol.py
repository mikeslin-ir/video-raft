"""CPU-only study definition. Rank and index fields in saved artifacts are one-based."""
import json
import random
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
from integrity import CODE, ART, SPLIT, sha
ROOT = CODE.parents[1]
PILOT = CODE.parent / 'stage0_pilot_20261201'
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(ROOT))
from pilot_common import CFG, CPU, object_hash, require, load_rows
from pilot_requests import OPTION_LINE
from stage0_vendor.common import read, save, rows
from stage0_vendor.options import shifts
from stage0_vendor.utils.frame_inference import saved_frame_timestamps
from scripts.construct_evidence import gold_ids, frame_evidence

POOL = CODE.parent / 'cgbench/simple_frames/evidence_pool.jsonl'
ALT = 'DONOR*-seed43'
R1 = ['FULL', 'BLIND', 'SINGLE*', 'DONOR*']
RANKS = [f'{family}_{rank}' for family in ('SINGLE','DONOR') for rank in range(1,9)]
R2 = RANKS + ['GOLD','REPLACE-GOLD','SHAM-REPLACE','CLEAR']
HIGH = ['GOLD-2x','GOLD-2x-upsampled']
PATTERNS = [r'\b1[.)]\s*\S.*?\b2[.)]\s*\S',r'(?<!\w)\(?A[.)]\s*\S.*?(?<!\w)\(?B[.)]\s*\S',
            r'\b1\s+[A-Z].*?\b2\s+[A-Z].*?\b3\s+[A-Z]']
RULES = dict(
    split='CG val 461 questions / 119 videos', shifts='stage0_vendor.options.shifts',
    production='maximum mean aligned natural log probability; ties first sorted original label',
    overlap='scripts/construct_evidence.py:190 gold_ids, all annotated intervals, positive intersection; point at t uses start <= t < end',
    selection='maximum shown JPEG count inside any half-open clue (point: exact equality), among overlapping retrieved clips; ties lowest retrieval rank; 134 absent contribute zero',
    rendering='unchanged caption, timestamp and ordered pixels, FULL display index recorded, isolated index 1',
    donor=dict(seed=42, pool='val retrieved clips in sorted UID/rank order, shuffled once for stable ties; exclude recipient video and previously assigned clip IDs within recipient',
        priority=['domain mismatch','question type set mismatch','number of numeric tolerances exceeded','sum of normalized absolute differences','seeded tie order'],
        duration_seconds=5, jpeg_count=1, caption_characters=100),
    replace='ascending affected slots; take next ranked distinct unused same-video non-clue tail clip; freeze other slots',
    sham='same tail clips in same order, non-clue slots sampled without replacement by Python Random("42:"+uid), then sorted; omit four infeasible rows',
    margin=0.25, robust='gold uniquely first every scheduled shift and mean gold minus best rival >= margin',
    rescue='robust and both FULL and BLIND production predictions wrong',
    bootstrap=dict(draws=5000,seed=42,method='NumPy default_rng; sorted videos sampled with replacement, all paired rows; divide by resampled question count; percentile linear 2.5/97.5'),
    route='build first if paired excess >= .05 and CI low > .02; else deprioritize if CI high < .05; else inconclusive',
    donor_seed_sensitivity='secondary tie-shuffle seed 43, same pool/criteria; only on approved round two if primary excess or CI endpoint is within 1 pp of its own routing threshold',
    near_tie='exclude a row if FULL or BLIND is wrong and its mean top-two gap < 0.25',
    embedded=dict(source='pilot fix review, writer-visible stem', regex=PATTERNS, flags='DOTALL'),
    clear=dict(commit='61ba031144524b05d62f4b699a4159d0702ce87b',layers=list(range(28,36)),alpha=.15,threshold=.15,
               attention='last decoder layer; replay shifted question, options and system answer instruction as a cached text-only continuation after canonical FULL, causal normalization over all keys; score only original decision state',
               salient='top four by mean attention over heads, query and clip tokens, stable display-order ties; sorted for joint probe',
               parity='same winning label and max absolute log-probability difference <= 0.001 per shift'),
    resolution='2x pixel cap 262144; native and bicubic-upsampled pilot low render matched per-image THW and visual tokens',
    trained_gate='at least 2 pp above stronger frozen HF FULL/CLEAR comparator; lower paired CI > 0; publish fixes and breaks')

def by_uid(path):
    result = {}
    for row in rows(path):
        require(row['uid'] not in result, f'Duplicate UID in {path}')
        result[row['uid']] = row
    return result

def sources():
    views = read(SPLIT/'inputs/views.json')
    ready = read(SPLIT/'inputs/ready.json')
    require(sha(SPLIT/'inputs/views.json')==ready['views_sha256'], 'Archived source manifest drift')
    for name,manifest in [('val-gold-V0.jsonl',views),('val-top32.jsonl',ready)]:
        require(sha(SPLIT/'inputs'/name)==manifest['files'][name], 'Wrong '+name)
    full = load_rows()
    gold = by_uid(SPLIT/'inputs/val-gold-V0.jsonl')
    require(full.keys() == gold.keys(), 'GOLD population')
    for u,r in full.items():
        require(all(r[k] == gold[u][k] for k in ('uid','video_id','options','question','answer','clue_intervals')), 'GOLD identity')
    return full, gold

def assignment(full, meta, seed=42):
    """Select eight distinct wrong clips per recipient without consuming any answer fields."""
    import numpy as np
    refs = [(u,i) for u in sorted(full) for i in range(8)]
    random.Random(seed).shuffle(refs)
    clips = [full[u]['evidence'][i] for u,i in refs]
    ids = np.array([c['clip_id'] for c in clips])
    videos = np.array([c['video_id'] for c in clips])
    domains = np.array([meta[u]['domain'] for u,i in refs])
    types = np.array([json.dumps(sorted(full[u]['question_type'])) for u,i in refs])
    def features(c):
        return (c['end_time']-c['start_time'],len(c['frame_paths']),len(c['caption']))
    values = np.array([features(c) for c in clips])
    tolerances = [RULES['donor'][k] for k in ('duration_seconds','jpeg_count','caption_characters')]
    matches = {}
    for u,r in sorted(full.items()):
        eligible = videos != r['video_id']
        domain = domains != meta[u]['domain']
        qtype = types != json.dumps(sorted(r['question_type']))
        selected = []
        for c in r['evidence']:
            diffs = np.abs(values-features(c))
            scaled = diffs/tolerances
            order = np.lexsort((scaled.sum(axis=1),(scaled>1).sum(axis=1),qtype,domain))
            j = int(order[eligible[order]][0])
            eligible &= ids != ids[j]
            v,i = refs[j]
            selected.append(dict(uid=v, rank=i+1, clip_id=str(ids[j]), same_domain=not domain[j],
                                 same_type=not qtype[j], absolute_differences=diffs[j].tolist()))
        matches[u] = selected
    return matches

def build_plan(full):
    meta = by_uid(SPLIT/'val.jsonl')
    tail = by_uid(SPLIT/'inputs/val-top32.jsonl')
    require(meta.keys() == full.keys() == tail.keys(), 'Validation UID mismatch')
    needed = {x['clip_id'] for r in tail.values() for x in r['candidates']}
    pool = {c['clip_id']:c for c in rows(POOL) if c['clip_id'] in needed}
    donors = assignment(full,meta)
    alternative = assignment(full,meta,43)
    plan = {}
    for u,r in full.items():
        ev = r['evidence']
        ranks = tail[u]['candidates']
        require([x['rank'] for x in ranks] == list(range(1,len(ranks)+1)), 'Tail rank order')
        keys = [x['clip_id'] for x in ranks]
        require(len(set(keys)) == len(keys) and keys[:8] == [c['clip_id'] for c in ev], 'Top-8 prefix')
        require(meta[u]['clue_intervals'] == r['clue_intervals'] and
                all(pool[k]['video_id'] == r['video_id'] for k in keys), 'Clue/video mismatch')
        for i,c in enumerate(ev,1):
            orig = frame_evidence(pool[c['clip_id']],i)
            require(all(c[k] == v for k,v in orig.items()) and c['retrieval_rank']==i, 'Pool reconstruction drift')
        hit = set(gold_ids(r,[pool[k] for k in keys]))
        slots = [i for i,k in enumerate(keys[:8],1) if k in hit]
        counts = [sum(any((a==t if a==b else a<=t<b) for a,b in r['clue_intervals'])
                      for t in saved_frame_timestamps(c)) for c in ev]
        star = max(slots,key=lambda i: counts[i-1]) if slots else None
        repl = [frame_evidence(pool[k],i) for i,k in enumerate(keys[8:],9) if k not in hit][:len(slots)]
        require(len(repl) == len(slots), f'Missing replacements {u}')
        nonclue = sorted(set(range(1,9))-set(slots))
        sham = sorted(random.Random('42:'+u).sample(nonclue,len(slots))) if len(nonclue)>=len(slots) else None
        stem = OPTION_LINE.split(r['question'],maxsplit=1)[0].strip()
        plan[u] = dict(video=r['video_id'],overlap=slots,jpeg_hits=counts,star=star,
                       full_display_index=star,alone_display_index=1 if star else None,
                       embedded=any(re.search(p,stem,re.S) for p in PATTERNS),
                       donors=donors[u],seed43=alternative[u][star-1] if star else None,replacements=repl,sham=sham)
    census = [len(plan),len({p['video'] for p in plan.values()}),sum(bool(p['star']) for p in plan.values()),
              sum(bool(p['star'] and p['jpeg_hits'][p['star']-1]) for p in plan.values()),
              sum(bool(p['sham']) for p in plan.values()),sum(p['embedded'] for p in plan.values()),
              sum(len(shifts(len(r['options']))) for r in full.values())]
    require(census == [461,119,327,292,323,20,2086], f'Census mismatch {census}')
    return plan

def view(arm,u,full,gold,plan):
    r,p = full[u],plan[u]
    if arm in ('FULL','CLEAR','CLEAR-off'):
        return r
    if arm == 'BLIND':
        return dict(r,evidence=[],gold_evidence_ids=None,retriever='simple')
    if arm == 'GOLD' or arm in HIGH:
        return gold[u]
    if arm.startswith(('SINGLE','DONOR')):
        rank = p['star'] if arm.endswith('*') or arm==ALT else int(arm.split('_')[1])
        if rank is None:
            return None
        if arm.startswith('DONOR'):
            d = p['seed43'] if arm==ALT else p['donors'][rank-1]
            c = full[d['uid']]['evidence'][d['rank']-1]
            require(c['video_id'] != r['video_id'] and c['clip_id']==d['clip_id'], 'Invalid donor identity')
            # Only this renderer binds validation to the donor video. Stem/options stay with recipient.
            return dict(r,video_id=c['video_id'],evidence=[c])
        return dict(r,evidence=[r['evidence'][rank-1]])
    slots = {'REPLACE-GOLD':p['overlap'],'SHAM-REPLACE':p['sham']}[arm]
    if slots is None:
        return None
    ev = list(r['evidence'])
    for i,c in zip(slots,p['replacements'],strict=True):
        ev[i-1] = dict(c,round=ev[i-1]['round'],round_rank=ev[i-1]['round_rank'],evidence_id=ev[i-1]['evidence_id'])
    return dict(r,evidence=ev)

def sidecars():
    cfg = read(CFG)
    # Includes tokenizer vocabulary, merges, chat templates and processor configs
    # in both HF load directories. Weight validation follows the pilot path.
    return sorted(p for key in ('adapter','model') for p in Path(cfg[key]).rglob('*')
                  if p.is_file() and p.suffix in {'.json','.txt','.jinja','.model','.tiktoken'})

def frozen():
    receipt = read(ART/'freeze.json')
    for p in sidecars():
        require(str(p) in receipt['files'], f'Unfrozen model or adapter sidecar: {p}')
    for name,h in receipt['files'].items():
        require(sha(Path(name)) == h, f'Frozen file changed: {name}')
    require(read(ART/'rules.json') == RULES, 'Rule drift')
    return read(ART/'plan.json'), object_hash(receipt)

def freeze():
    ART.mkdir(exist_ok=True)
    if (ART/'freeze.json').exists():
        frozen()
        return
    full,gold = sources()
    plan = build_plan(full)
    save(ART/'rules.json',RULES)
    save(ART/'plan.json',plan)
    from schedule import full_lengths
    if not (ART/'full-lengths.json').exists():
        save(ART/'full-lengths.json',full_lengths(full))
    jpeg_paths = {f for u,r in full.items() for c in r['evidence']+gold[u]['evidence']+plan[u]['replacements'] for f in c['frame_paths']}
    save(ART/'jpeg-hashes.json',{p:sha(Path(p)) for p in sorted(jpeg_paths)})
    from stage0_vendor.common import atomic
    atomic(ART/'rules.json.sha256',sha(ART/'rules.json')+'  rules.json\n')
    write_receipt()
    frozen()

def write_receipt():
    files = [ART/'rules.json.sha256',ART/'jpeg-hashes.json',ART/'full-lengths.json',ART/'rules.json',ART/'plan.json',CFG,*sidecars(), SPLIT/'val.jsonl',*(SPLIT/'inputs'/('val-'+s+'.jsonl') for s in ('top8','top32','gold-V0')),
             ROOT/'scripts/construct_evidence.py', *(p for p in sorted(CODE.glob('*.py')) if p.name!='cpu_tests.py'), *sorted(CODE.glob('launch_*.sh')),
             *(CODE/'third_party/CLEAR/src/clear_video'/s for s in ('attention.py','core.py')),
             *sorted(PILOT.rglob('*.py'))]
    save(ART/'freeze.json',dict(files={str(p):sha(p) for p in files}))

if __name__ == '__main__':
    freeze()
