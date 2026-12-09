"""Score only complete, committed A4 predictions; an interrupted label read fails closed."""
import hashlib
import json
import os
import numpy as np
from a4_common import ARMS, check, key, label_stream, module_file, read, s7, signed, verified

def prediction_binding(root, rows, identity, uid_digest):
    check(key(sorted(rows)) == uid_digest, 'Incomplete A4 population')
    for u, r in rows.items():
        check(r['uid'] == u and set(r['predictions']) == set(ARMS) and
              all(type(p) is int and 0 <= p < len(r['options']) for p in r['predictions'].values()),
              'Incomplete or invalid predictions for ' + u)
    preds = {u: r['predictions'] for u, r in rows.items()}
    return preds, dict(registration=identity, uid_hash=uid_digest, predictions=key(preds),
                       blind_questions=key(rows), costs=key(verified(root / 'costs.json')))

def commit_predictions(root, rows, identity, uid_digest):
    preds, binding = prediction_binding(root, rows, identity, uid_digest)
    signed(root / 'blind-questions.json', rows)
    signed(root / 'predictions.json', preds)
    return signed(root / 'commit.json', binding)

def join_once(root, rows, binding, source, source_digest):
    from scripts.construct_evidence import gold_ids
    dest = root / 'outcomes.json'
    if dest.exists():
        packet = verified(dest)
        check(read(root / 'label-read.json') == binding and packet['commit'] == key(binding) and packet['label_sha256'] == source_digest and
              packet['rows'].keys() == rows.keys(), 'Stale A4 outcomes')
        return packet['rows']
    with (root / 'label-read.json').open('x') as f:
        json.dump(binding, f)
        f.flush()
        os.fsync(f.fileno())
    outcomes = {}
    h = hashlib.sha256()
    with label_stream(source) as stream:
        for raw in stream:
            h.update(raw)
            label = json.loads(raw)
            u = label['uid']
            q = rows[u]
            check(u not in outcomes and (label['video_id'], label['question'], label['options']) ==
                  (q['video'], q['question'], q['option_text']), 'Label identity drift')
            gold = q['options'].index(label['answer'])
            hit = bool(gold_ids(label, q['pair_windows'])) if label.get('clue_intervals') else None
            meta = {k: v for k, v in label.items() if k.startswith('time_reference') or k in
                    ('question_type', 'video_type', 'gold_start_time', 'gold_end_time', 'clue_intervals')}
            outcomes[u] = dict(gold=gold, gold_in_top2=gold in q['leaders'], pair_clue_hit=hit, **meta)
    check(h.hexdigest() == source_digest and outcomes.keys() == rows.keys(), 'Label stream drift')
    signed(dest, dict(commit=key(binding), label_sha256=source_digest, rows=outcomes))
    return outcomes

def score(root, identity, uid_digest, source, source_digest):
    rows = verified(root / 'blind-questions.json')
    # Re-verify all three commitments on every replay before entering the label scope.
    preds, binding = prediction_binding(root, rows, identity, uid_digest)
    check(verified(root / 'commit.json') == binding and verified(root / 'predictions.json') == preds,
          'Predictions differ from the immutable A4 commit')
    outcomes = join_once(root, rows, binding, source, source_digest)
    for u, r in rows.items():
        r.update(outcomes[u])
    signed(root / 'questions.json', rows)
    us = sorted(rows)
    videos = [rows[u]['video'] for u in us]
    compare = module_file('a4_comparison', s7.CODE / 'analyze.py').comparison
    flags = {a: np.array([rows[u]['predictions'][a] == rows[u]['gold'] for u in us], int) for a in ARMS}
    arms = {}
    for a, correct in flags.items():
        arms[a] = dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
                       paired={b: compare(correct - flags[b], videos) for b in ('R8', 'C2') if b != a})
    return signed(root / 'summary.json', dict(study='A4', purpose='exploratory development',
                  registration=identity, commit=key(binding), questions=len(us), videos=len(set(videos)),
                  questions_digest=key(rows), arms=arms, bootstrap=dict(unit='video', draws=5000, seed=42),
                  **verified(root / 'costs.json')))
