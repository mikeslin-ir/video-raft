"""Answer-only baseline prompts with reproducible evidence ordering."""
import hashlib
import random
import re
from .data import question_options

PROMPT_VERSION = 2


def uses_candidate_layout(row):
    return row.get('retriever') == 'simple' or row.get('evidence_construction') in {
        'random-negative', 'retriever-aware', 'temporal-negative', 'semantic-negative'}


def simple_question_header(row):
    """Render choices once, before evidence, including legacy embedded-choice rows."""
    choices, embedded = question_options(row)
    question = row['question']
    if embedded:
        question = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*', question, maxsplit=1)[0].strip()
    options = '\n'.join(f'({label}) {choices[label]}' for label in sorted(choices))
    return f'Question: {question}\n\nAnswer Options:\n{options}\n\nCandidate Evidence:\n'


def simple_evidence_header(index, item):
    source = item.get('source_id')
    suffix = f' | source={source}' if source is not None and str(source) else ''
    return f"[E{index} | {item['timestamp']}{suffix}]\n{item['caption']}\n"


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
              'Return exactly two lines: Relevant Evidence: E1, E2 (use the relevant evidence labels from this prompt, or NONE if no evidence supports the answer), then Answer: X (replace X with your chosen option).')
    user = ('Question:\n' + row['question'] + '\n\nEvidence:\n' + '\n\n'.join(blocks) + option_suffix)
    if uses_candidate_layout(row):
        user = simple_question_header(row) + '\n'.join(
            simple_evidence_header(i, item) for i, item in enumerate(evidence, 1))
    messages = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]
    return messages, [e['clip_id'] for e in evidence]
