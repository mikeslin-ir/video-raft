"""Expand each input clip's saved JPEG directory and label every candidate."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

from common import FRAMES, OLD, POOLS, ROOT, SPLIT, digest, indexed, read, rows


def import_design():
    # Its study.py initializes vLLM directories even on import. Supply just its
    # read-only dependencies so importing the original sampling code has no writes.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    shim = ModuleType('study')
    shim.HERE, shim.META = OLD, ROOT / 'VTS/metadata'
    shim.read, shim.digest = read, digest
    def dataset(name):
        catalog = read(OLD.parent / 'solver_retrain_20261122/inputs/catalog.json')
        return list(rows(Path(catalog[name]['data'])))
    shim.dataset = dataset
    spec = importlib.util.spec_from_file_location('clue_bound_design', OLD / 'design.py')
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get('study')
    sys.modules['study'] = shim
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules['study']
        else:
            sys.modules['study'] = previous
    return module


design = import_design()


def label(path, intervals):
    return int(design.distance(design.second(path), intervals) <= 0.5)


def expand(row):
    video = row['video_id']
    paths = set()
    for clip in row['evidence']:
        sampled = clip['frame_paths']
        folder = Path(sampled[0]).parent
        if (clip['video_id'] != video or folder.parent != FRAMES / video
                or folder.is_symlink() or folder.parent.is_symlink()):
            raise ValueError(f'{row["uid"]}: wrong clip directory {folder}')
        group = design.inventory(folder)
        if not set(sampled).issubset(group) or paths.intersection(group):
            raise ValueError(f'{row["uid"]}: repeated clip or invalid paths')
        if any(not Path(p).name.startswith(video + '_') or Path(p).is_symlink() for p in group):
            raise ValueError(f'{row["uid"]}: unexpected saved frame in {folder}')
        paths.update(group)
    if not paths:
        raise ValueError(f'{row["uid"]}: empty pool')
    ordered = sorted(paths, key=lambda p: (design.second(p), p))
    return ordered, [label(p, row['clue_intervals']) for p in ordered]


def build():
    qs = indexed(SPLIT / 'val.jsonl')
    inputs = [indexed(SPLIT / 'inputs' / f'val-{name}.jsonl')
              for name in ('gold-V0', 'top8', 'gold-clue48')]
    if len(qs) != 461 or any(source.keys() != qs.keys() for source in inputs):
        raise ValueError('Val views must cover exactly the 461 split UIDs')
    samples, all_paths = [], set()
    checks = dict(selected=0, outside=0, outside_gold_pool=0, half_open_disagreements={p: 0 for p in POOLS})
    for uid, q in qs.items():
        gold, top8, clue = (source[uid] for source in inputs)
        for view in (gold, top8, clue):
            if any(q[k] != view[k] for k in ('video_id','clue_intervals','question','options')):
                raise ValueError(f'{uid}: inconsistent input views')
        if len(top8['evidence']) != 8:
            raise ValueError(f'{uid}: expected eight retrieval clips')
        # The saved gold view already applied the split's eight-clip cap.
        spec = design.plan(dict(gold, oracle_truncated=False), 'G-clue48')
        expected = [(c['id'], c['frames']) for c in spec['clips']]
        actual = [(e['clip_id'], e['frame_paths']) for e in clue['evidence']]
        if expected != actual:
            raise ValueError(f'{uid}: G-clue48 replay differs from the saved validation view')
        sample = {k: q[k] for k in ('uid', 'video_id', 's5_label', 'single_interval', 'question_type')}
        question = q['question'].strip()
        options = ' '.join(f'{k}. {q["options"][k]}' for k in sorted(q['options']))
        sample.update(texts=[question, f'{question} Options: {options}'], pools={})
        for name, view in zip(POOLS, (gold, top8)):
            paths, labels = expand(view)
            sample['pools'][name] = dict(paths=paths, labels=labels)
            all_paths.update(paths)
            checks['half_open_disagreements'][name] += sum(
                y != any(a <= design.second(p) < b for a,b in q['clue_intervals'])
                for p,y in zip(paths, labels))
        gold_paths = set(sample['pools']['P-gold']['paths'])
        for clip in clue['evidence']:
            for p in clip['frame_paths']:
                checks['selected'] += 1
                checks['outside'] += 1 - label(p, q['clue_intervals'])
                checks['outside_gold_pool'] += p not in gold_paths
        samples.append(sample)
    paths = sorted(all_paths)
    ids = {p:i for i,p in enumerate(paths)}
    for q in samples:
        for pool in q['pools'].values():
            pool['ids'] = [ids[p] for p in pool.pop('paths')]
    return dict(paths=paths, seconds=list(map(design.second, paths)), questions=samples, archive_audit=checks)


def summarize(m):
    stats = {}
    for name in POOLS:
        pools = [q['pools'][name] for q in m['questions']]
        eligible = [p for p in pools if name == 'P-gold' or any(p['labels'])]
        stats[name] = dict(questions=len(pools), eligible=len(eligible),
                           memberships=sum(len(p['ids']) for p in pools),
                           unique=len({i for p in pools for i in p['ids']}),
                           eligible_memberships=sum(len(p['ids']) for p in eligible),
                           positives=sum(sum(p['labels']) for p in pools),
                           both=sum(0 < sum(p['labels']) < len(p['ids']) for p in eligible))
    return stats
