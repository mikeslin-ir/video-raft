"""Model-independent evidence selection and supervised target construction."""
from .prompting import build_prompt


def select_evidence(row, setting):
    if row.get('answer') not in row['options']:
        raise ValueError(f"{row['uid']}: SFT requires a valid answer")
    if setting == 'answer-only':
        return row
    if setting != 'oracle-only':
        raise ValueError(f'unsupported training setting: {setting}')
    gold = set(row.get('gold_evidence_ids', []))
    available = {item['clip_id'] for item in row['evidence']}
    if not gold or not gold <= available:
        raise ValueError(f"{row['uid']}: oracle-only requires nonempty gold_evidence_ids and ALL gold clips in evidence")
    return {**row, 'evidence': [item for item in row['evidence'] if item['clip_id'] in gold]}


def supervised_messages(row, setting, order, seed):
    selected = select_evidence(row, setting)
    messages, clip_ids = build_prompt(selected, order, seed, mode='answer-only')
    # Future RAFT target construction belongs here, after prompt labels are assigned.
    return messages, selected['answer'], clip_ids


def check_disjoint(train, validation):
    for key in ('uid', 'video_id'):
        overlap = {r[key] for r in train} & {r[key] for r in validation}
        if overlap:
            raise ValueError(f'train/validation {key} overlap: {sorted(overlap)[:5]}')
