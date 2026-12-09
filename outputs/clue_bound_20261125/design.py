"""Clue-frame sampling and the eight-clip cap for archived V0 prompts."""
from functools import lru_cache
import json
from pathlib import Path

from study import HERE, META, dataset, digest, read
from scripts.prepare_oracle import oracle_row
from utils.frame_inference import saved_frame_timestamps

JOBS = ('T8-clue', 'G-clue6', 'G-clue48')
DATA = dict(zip(JOBS, ('D4-CG', 'D1', 'D1')))
POOL = HERE.parent / 'cgbench/simple_frames/evidence_pool.jsonl'


def jsonlines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


@lru_cache(None)
def questions(data):
    return {r['uid']: r for r in dataset(data)}


@lru_cache(None)
def second(path):
    return int(saved_frame_timestamps({'frame_paths': [path]})[0])


@lru_cache(None)
def inventory(folder):
    paths = [str(p) for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg')]
    paths.sort(key=second)
    if not paths or len(set(map(second, paths))) != len(paths):
        raise ValueError(f'Empty directory or repeated timestamp in {folder}')
    return paths


def distance(t, intervals):
    return min(max(a-t, 0, t-b) for a, b in intervals)


def evenly(items, n):
    """Sample ordered items at endpoint-inclusive ranks round(i*(N-1)/(n-1))."""
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[(len(items)-1)//2]]
    return [items[round(i*(len(items)-1)/(n-1))] for i in range(n)]


@lru_cache(None)
def truncated_pool():
    if digest(POOL) != read(META/'source_hashes.json')[str(POOL)]:
        raise ValueError('CGBench clip pool checksum mismatch')
    needed = {i for q in questions('D1').values() if q['oracle_truncated']
              for i in q['gold_evidence_ids']}
    clips = {}
    with POOL.open() as stream:
        for line in stream:
            clip = json.loads(line)
            key = clip['clip_id']
            if key in needed:
                if key in clips:
                    raise ValueError(f'Duplicate gold clip {key}')
                clips[key] = clip
    if clips.keys() != needed:
        raise ValueError(f'Missing gold clips: {needed - clips.keys()}')
    return clips


@lru_cache(None)
def capped_evidence(uid):
    row = questions('D1')[uid]
    pool = truncated_pool()
    chronological = sorted(row['gold_evidence_ids'], key=lambda k: (pool[k]['start_time'], k))
    chosen = evenly(chronological, 8)
    # Reuse D1's overlap ordering, captions, position labels and V0 frame counts.
    return oracle_row(dict(row, gold_evidence_ids=chosen), pool)['evidence']


def selection_row(row, job):
    if job in ('G-clue6', 'G-clue48') and row['oracle_truncated']:
        return dict(row, evidence=capped_evidence(row['uid']))
    return row


def plan(row, job):
    row = selection_row(row, job)
    intervals = row['clue_intervals']
    evidence = row['evidence']
    pools, hits = [], []
    for e in evidence:
        pool = inventory(Path(e['frame_paths'][0]).parent)
        if not set(e['frame_paths']) <= set(pool):
            raise ValueError(f"Archived frame outside clip directory: {e['clip_id']}")
        pools.append(pool)
        hits.append([p for p in pool if distance(second(p), intervals) <= .5])
    count = sum(map(len, hits))
    fallback = job == 'G-clue48' and count < 6*len(evidence)
    if job != 'G-clue48' or fallback:
        selected = []
        for e, pool, hit in zip(evidence, pools, hits):
            n = len(e['frame_paths'])
            if not hit:
                selected.append(e['frame_paths'])
                continue
            near = sorted(set(pool)-set(hit), key=lambda p: (distance(second(p), intervals), second(p)))
            selected.append(sorted(evenly(hit, n) + near[:max(0,n-len(hit))], key=second))
    else:
        # Reserve a nearest-to-clue frame for every clip with zero candidates.
        selected = [[] if hit else [min(pool, key=lambda p: (distance(second(p), intervals), second(p)))]
                    for pool, hit in zip(pools, hits)]
        timeline = sorted(((second(p), i, p) for i, hit in enumerate(hits) for p in hit))
        slots = 48 - sum(map(len, selected))
        for _, i, p in evenly(timeline, slots):
            selected[i].append(p)
        # Repair any omitted nonempty clip at minimum time displacement.
        for i, group in enumerate(selected):
            if group:
                continue
            p = min(hits[i], key=lambda p: (distance(second(p), intervals), second(p)))
            _, j, old = min((abs(second(p)-second(f)), j, f) for j,s in enumerate(selected)
                            if len(s)>1 for f in s)
            selected[j].remove(old)
            group.append(p)
    clips = []
    for e, group, hit in zip(evidence, selected, hits):
        paths = sorted(group, key=second)
        archive = (job != 'G-clue48' or fallback) and not hit
        clips.append(dict(id=e['clip_id'], frames=paths, in_clue_available=len(hit),
                          rule='archive' if archive else 'select',
                          pads=[] if archive else [p for p in paths if p not in hit]))
    return dict(uid=row['uid'], view=job, fallback=fallback, in_clue_available=count, clips=clips)


def materialize(spec):
    row = selection_row(questions(DATA[spec['view']])[spec['uid']], spec['view'])
    if [e['clip_id'] for e in row['evidence']] != [c['id'] for c in spec['clips']]:
        raise ValueError(f"{row['uid']}: unexpected selected clip order")
    evidence = [dict(e, frame_paths=c['frames']) for e,c in zip(row['evidence'],spec['clips'])]
    return dict(row, evidence=evidence, source_uid=row['uid'], view=spec['view'])
