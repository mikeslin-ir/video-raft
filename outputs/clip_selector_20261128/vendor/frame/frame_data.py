"""Build split-local clip inventories, frozen question views and rank-to-clip mappings."""
from dataclasses import dataclass
from pathlib import Path
import random

from binding import DATA, KINDS, SPLITS, baseline, indexed, read, rows, save, require_cpu
from common import FRAMES
from pools import design, label
from prepare_inputs import oracles, verified_ready


def manifest(split):
    return DATA / 'manifests' / (split + '.json')


def prepare():
    require_cpu()
    verified_ready()
    partitions = baseline.split_rows()
    source = baseline.SRC / 'evidence_pool.jsonl'
    catalog = {c['clip_id']:c for c in rows(source)}
    counts = {}
    for split, questions in partitions.items():
        top = indexed(baseline.view_path(split, 'top8'))
        ranks = indexed(baseline.view_path(split, 'top32'))
        gold = indexed(baseline.view_path(split, 'gold-V0')) if split != 'train' else {}
        clues = indexed(baseline.view_path(split, 'gold-clue48')) if split != 'train' else {}
        expected = {q['uid'] for q in questions}
        assert set(top) == set(ranks) == expected
        if split != 'train':
            assert set(gold) == set(clues) == expected
        clips, entries, folders = {}, {}, set()
        for q in questions:
            uid, vid = q['uid'], q['video_id']
            r = top[uid]
            assert all(q[k] == r[k] for k in ('uid','video_id','question','answer','options','clue_intervals'))
            gold_row, clue, _ = oracles(r, [catalog[i] for i in r['gold_evidence_ids']])
            if split != 'train':
                assert gold[uid] == gold_row and clue == clues[uid]
            ordered = [x['clip_id'] for x in ranks[uid]['candidates']]
            assert ranks[uid]['video_id'] == vid and len(set(ordered)) == len(ordered) <= 32
            assert [x['rank'] for x in ranks[uid]['candidates']] == list(range(1,len(ordered)+1))
            assert ordered[:8] == [e['clip_id'] for e in r['evidence']]
            entries[uid] = dict(q=q, top32=ordered, gold=gold_row, top8=r)
            for key in dict.fromkeys(ordered + [e['clip_id'] for e in gold_row['evidence']]):
                c = catalog[key]
                assert c['video_id'] == vid
                if key in clips:
                    continue
                folder = Path(c['frame_path'])
                assert folder.parent == FRAMES / vid and folder.resolve() == folder and folder not in folders
                folders.add(folder)
                paths = design.inventory(folder)
                assert set(paths) == set(c['frame_files'])
                assert all(Path(p).name.startswith(vid + '_') and not Path(p).is_symlink() for p in paths)
                clips[key] = dict(video=vid, caption=c['caption'], paths=paths,
                                  seconds=[design.second(p) for p in paths])
            for row in (r,gold_row):
                assert 1 <= len(row['evidence']) <= 8
                for e in row['evidence']:
                    c = clips[e['clip_id']]
                    assert e['video_id'] == vid and e['caption'] == c['caption']
                    assert set(e['frame_paths']) <= set(c['paths'])
        store = dict(clips=clips, entries=entries)
        counts[split] = dict(questions=len(entries), clips=len(clips), frames=sum(len(c['paths']) for c in clips.values()),
                             short_gold=sum(len(pool(store,u,'gold').paths)<48 for u in entries))
        save(manifest(split), store)
        print(split, counts[split], flush=True)
        design.second.cache_clear()
        design.inventory.cache_clear()
    save(DATA / 'census.json', counts)


@dataclass
class Pool:
    uid: str
    kind: str
    row: dict
    paths: list
    seconds: list
    slots: list
    positions: list
    ranks: list
    labels: list

    def clip_sizes(self):
        return tuple(
            self.slots.count(i) for i in range(len(self.row['evidence'])))

    def choice(self, indices, view=None):
        ids = sorted(map(int, indices))
        if len(ids) > 48 or len(ids) != len(set(ids)) or not ids or ids[0] < 0 or ids[-1] >= len(self.paths):
            raise ValueError('Invalid selected frame indices')
        groups = [[] for _ in self.row['evidence']]
        for i in ids:
            groups[self.slots[i]].append(self.paths[i])
        evidence = [dict(e,frame_paths=g) for e,g in zip(self.row['evidence'], groups)]
        row = dict(self.row, evidence=evidence)
        return row if view is None else dict(row, source_uid=self.uid, view=view)

    def v0(self):
        indices = {p:i for i,p in enumerate(self.paths)}
        return [indices[p] for e in self.row['evidence'] for p in e['frame_paths']]


def pool(store, uid, kind):
    row = store['entries'][uid][kind]
    paths, seconds, positions, slots, ranks = [], [], [], [], []
    for slot, e in enumerate(row['evidence']):
        c = store['clips'][e['clip_id']]
        assert c['video'] == row['video_id']
        n = len(c['paths'])
        paths.extend(c['paths'])
        seconds.extend(c['seconds'])
        positions.extend(range(n))
        slots.extend([slot]*n)
        ranks.extend([0 if kind=='gold' else e['retrieval_rank']]*n)
    return Pool(uid,kind,row,paths,seconds,slots,positions,ranks,
                [label(p,row['clue_intervals']) for p in paths])


def schedule(uids, seed, pools='mixed'):
    """One pool per question, with the same seeded UID order in either mode."""
    if pools not in ('mixed', 'top8'):
        raise ValueError("f1_pools must be 'mixed' or 'top8'")
    ids = sorted(uids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    pairs = [(u, KINDS[i%2] if pools == 'mixed' else 'top8') for i,u in enumerate(ids)]
    rng.shuffle(pairs)
    return pairs


if __name__ == '__main__':
    prepare()
