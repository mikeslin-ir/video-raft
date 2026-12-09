import random
import re
from collections import defaultdict
from pathlib import Path

from pilot_common import require
from stage0_vendor import common
from stage0_vendor.rotation import shifted
from stage0_vendor.utils.frame_inference import saved_frame_timestamps

INSTRUCTION = ('Write up to eight short factual observations that help answer the question. '
               'Cite the frame IDs for each observation. Give counts, visible text, colours, '
               'positions and temporal order where relevant. If the needed fact is absent, '
               'write "not visible in the frames".')
OPTION_LINE = re.compile(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*')


def writer_messages(row):
    stem = OPTION_LINE.split(row['question'], maxsplit=1)[0].strip()
    require(stem and len(row['evidence']) == 8, 'Empty stem or missing clips')
    content = [dict(type='text', text=f'{INSTRUCTION}\nQuestion: {stem}\n')]
    # The source solver sorts by these display positions before assigning neutral IDs.
    clips = sorted(row['evidence'], key=lambda e: (e['round'], e['round_rank']))
    for i, clip in enumerate(clips, 1):
        paths = clip['frame_paths']
        require(1 <= len(paths) <= 6, 'Unexpected JPEG count')
        for j, (path, ts) in enumerate(zip(paths, saved_frame_timestamps(clip), strict=True), 1):
            content.extend([dict(type='text', text=f'\nE{i}F{j} at {ts:g} s\n'),
                            dict(type='image', image=str(Path(path).resolve(strict=True)),
                                 min_pixels=4096, max_pixels=131072)])
    return [dict(role='user', content=content)]


def solver_request(proc, row, k, cfg):
    msg, _, _ = common.build(shifted(row, k), cfg)
    req = common.request_for(proc, msg)
    req['prompt'] += 'Answer:'
    return req


def parity_sample(rows):
    rng = random.Random(42)
    eight = rng.sample(sorted(u for u,r in rows.items() if len(r['options']) == 8), 5)
    return eight + rng.sample(sorted(rows.keys() - set(eight)), 20)


def writer_sample(census):
    heavy = sorted(census, key=lambda u: (-census[u]['tokens'], u))[:10]
    groups = defaultdict(list)
    for u in sorted(census.keys() - set(heavy)):
        groups[census[u]['video']].append(u)
    rng = random.Random(42)
    vids = rng.sample(sorted(groups), 10)
    return heavy + [rng.choice(groups[v]) for v in vids]
