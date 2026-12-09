"""Model-independent targets for answer-only and evidence-plus-answer SFT."""
from .prompting import build_prompt


def supervision_fields(row, mode, order):
    if row.get('answer') not in row['options']:
        raise ValueError(f"{row['uid']}: SFT requires a valid answer")
    answer = f"Answer: {row['answer']}"
    if mode == 'answer-only':
        return {'target': answer}
    if mode not in ('raft', 'evidence-answer'):
        raise ValueError(f'unsupported training mode: {mode}')
    if 'gold_evidence_ids' not in row:
        raise ValueError(f"{row['uid']}: raft requires gold_evidence_ids (or gold_clip_ids)")
    gold = set(row['gold_evidence_ids'])
    labels = [int(clip_id in gold) for clip_id in order]
    if row.get('gold_absent') and any(labels):
        raise ValueError(f"{row['uid']}: gold-absent row contains displayed gold evidence")
    selected = ', '.join(f'E{i}' for i, label in enumerate(labels, 1) if label) or 'NONE'
    return {'target': f'Relevant Evidence: {selected}\n{answer}', 'evidence_labels': labels}


def supervised_record(row, mode, order, seed):
    messages, clip_ids = build_prompt(row, order, seed,
                                     mode='raft' if mode in ('raft', 'evidence-answer') else 'answer-only')
    return {'uid': row['uid'], 'messages': messages, 'evidence_order': clip_ids,
            **supervision_fields(row, mode, clip_ids)}


def check_disjoint(train, validation):
    for key in ('uid', 'video_id'):
        overlap = {r[key] for r in train} & {r[key] for r in validation}
        if overlap:
            raise ValueError(f'train/validation {key} overlap: {sorted(overlap)[:5]}')
