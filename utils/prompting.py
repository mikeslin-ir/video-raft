"""Answer-only baseline prompts with reproducible evidence ordering."""
import hashlib
import random
from .data import question_options


def build_prompt(row, order='shuffled', seed=42, mode='answer-only'):
    evidence = list(row['evidence'])
    if order == 'shuffled':
        digest = hashlib.sha256(f"{seed}:{row['uid']}".encode()).digest()
        random.Random(int.from_bytes(digest[:8], 'big')).shuffle(evidence)
    elif order != 'retrieval':
        raise ValueError('unknown evidence order')
    blocks = [f"[E{i} | {e['timestamp']}]\n{e['caption']}" for i, e in enumerate(evidence, 1)]
    choices, embedded = question_options(row)
    options = '\n'.join(f'{label}. {choices[label]}' for label in sorted(choices))
    option_suffix = '' if embedded else '\n\nOptions:\n' + options
    if mode not in ('answer-only', 'raft'):
        raise ValueError('unknown evaluation mode')
    system = ('Answer the multiple-choice video question using the candidate evidence. '
              f'Output exactly "Answer: X", replacing X with one of {", ".join(sorted(choices))}. '
              'Do not include the option text or any explanation.' if mode == 'answer-only' else
              'Answer the multiple-choice question using the retrieved video evidence. Some evidence may be irrelevant. Use timestamps for temporal reasoning. '
              'Return exactly two lines: Relevant Evidence: E1, E2 (use the relevant evidence labels from this prompt, or NONE if no evidence supports the answer), then Answer: B (replace B with your chosen option).')
    messages = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': 'Question:\n' + row['question'] + '\n\nEvidence:\n' + '\n\n'.join(blocks) + option_suffix},
    ]
    return messages, [e['clip_id'] for e in evidence]
