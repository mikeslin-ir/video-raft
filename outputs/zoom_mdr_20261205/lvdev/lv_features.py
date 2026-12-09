"""Reconstruct the registered LVBench transfer inputs under the A4 artifact root."""
import json
from a4_common import ART, HERE, ROOT, check, key, module_file, read, s7, sha, verified, hardware

def public_sources():
    from v5_common import pinned_s7, s7_freeze
    plan = pinned_s7('baseline-manifest.json', 'lvbench')
    rows = {u: q['row'] for u, q in plan['questions'].items()}
    check(all(set(r) == {'uid', 'video_id', 'question', 'options', 'retriever'}
              for r in rows.values()), 'Unexpected fields in public projection')
    with (s7.LV / 'top32.jsonl').open() as f:
        ranks = {r['uid']: r['candidates'] for r in map(json.loads, f)}
    needed = {c['clip_id'] for candidates in ranks.values() for c in candidates}
    fields = ('clip_id', 'video_id', 'start_time', 'end_time', 'timestamp', 'caption', 'frame_files', 'source_id')
    clips = {}
    with (s7.OUT / 'lvbench/simple_frames/evidence_pool.jsonl').open('rb') as f:
        for line in f:
            cid = line.split(b'"', 4)[3].decode()
            if cid in needed:
                record = json.loads(line)
                clips[cid] = {k: record[k] for k in fields if k in record}
    check(key([rows, ranks, clips]) == s7_freeze()['lvbench_input_hash'], 'LVBench transfer input drift')
    return rows, ranks, clips

def load_data(cards, identity):
    from encoder_probe import validated_probe
    from populations import s1_scores
    from s7_state import AMENDMENT
    from v5_common import s7_freeze
    import s7_features as f
    rows, ranks, clips = public_sources()
    parity = validated_probe(sha(s7.ART / AMENDMENT))
    f.ART = ROOT
    scheduler = module_file('a4_s7_encoder_schedule', s7.CODE / 'launch.py')
    scheduler.ART = ROOT
    # S7's encoder parity receipt binds its own freeze. The new shards bind A4.
    scheduler.validated_probe = lambda _: parity
    for name in ('qwen', 'siglip'):
        todo = s7.ART / 'features' / (name + '-todo.json')
        check(sha(todo) == s7_freeze()['files'][str(todo)], 'Frozen encoder work list changed')
        s7.commit(ROOT / 'features' / todo.name, read(todo))
        jobs = scheduler.feature_batches(name, identity)
        if jobs:
            hardware().launch_workers('features', name, jobs, cards)
    scheduler.validate_features(identity)
    transfer = module_file('a4_transfer', HERE / 'transfer.py')
    transfer.ART = ROOT
    bank = transfer.reconstruct(f, rows, ranks, clips, [s7.LV / f'siglip-{i}.sqlite' for i in (0, 1)])
    receipt = ROOT / 'features/lv-options.json'
    if receipt.exists():
        check(verified(receipt) == dict(input=key([rows, ranks, clips]), sha256=sha(receipt.with_suffix('.npz'))),
              'Saved LVBench feature binding mismatch')
    else:
        transfer.persist(rows, ranks, clips, bank)
    return dict(rows=rows, ids={u: [c['clip_id'] for c in candidates] for u, candidates in ranks.items()},
                clips=clips, bank=bank, s1=s1_scores(bank, verified(ART / 's1.json'), False))
