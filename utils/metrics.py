"""Conservative answer parsing and QA accuracy; invalid answers are incorrect."""
import re


def parse_answer(text, options):
    match = re.fullmatch(r'\s*(?:Answer\s*:\s*)?\(?([A-Z])\)?[.]?\s*', text, re.I)
    answer = match.group(1).upper() if match else None
    return answer if answer in options else None


def score(rows):
    labeled = [r for r in rows if r.get('gold_answer') is not None]
    def accuracy(items):
        return sum(r['prediction'] == r['gold_answer'] for r in items) / len(items) if items else None
    categories = sorted({c for r in labeled for c in r.get('question_type', [])})
    invalid = sum(r['prediction'] is None for r in rows)
    return {
        **evidence_metrics(rows),
        'num_examples': len(rows), 'num_labeled': len(labeled),
        'accuracy': accuracy(labeled), 'num_invalid': invalid,
        'invalid_answer_rate': invalid / len(rows) if rows else None,
        'category_accuracy': {c: accuracy([r for r in labeled if c in r.get('question_type', [])]) for c in categories},
        'input_tokens': sum(r.get('input_tokens', 0) for r in rows),
        'output_tokens': sum(r.get('output_tokens', 0) for r in rows),
        'generation_seconds': sum(r.get('generation_seconds', 0) for r in rows),
    }


def parse_output(text, options, evidence_order, mode):
    if mode == 'answer-only':
        return {'prediction': parse_answer(text, options)}
    answer_lines = re.findall(r'^Answer:\s*([^\n]+)$', text.strip(), re.M)
    prediction = parse_answer(answer_lines[0], options) if len(answer_lines) == 1 else None
    match = re.fullmatch(r'Relevant Evidence:\s*([^\n]+)\nAnswer:\s*[^\n]+', text.strip())
    selected = None
    if match:
        labels = match.group(1).strip()
        if labels == 'NONE':
            selected = []
        elif re.fullmatch(r'E[1-9]\d*(?:\s*,\s*E[1-9]\d*)*', labels):
            indices = [int(x.strip()[1:]) - 1 for x in labels.split(',')]
            if len(set(indices)) == len(indices) and all(i < len(evidence_order) for i in indices):
                selected = [evidence_order[i] for i in indices]
    return {'prediction': prediction, 'selected_evidence_ids': selected,
            'evidence_output_valid': selected is not None}


def evidence_metrics(rows):
    raft = [r for r in rows if r.get('mode') == 'raft']
    labeled = [r for r in raft if r.get('gold_evidence_ids') is not None]
    values = []
    for row in labeled:
        gold = set(row['gold_evidence_ids'])
        selected = row.get('selected_evidence_ids')
        if selected is None:
            values.append((0., 0., 0.))
            continue
        selected = set(selected)
        hits = len(selected & gold)
        precision = hits / len(selected) if selected else float(not gold)
        recall = hits / len(gold) if gold else float(not selected)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        values.append((precision, recall, f1))
    return {
        'num_evidence_labeled': len(labeled),
        'invalid_evidence_rate': sum(not r.get('evidence_output_valid', False) for r in raft) / len(raft) if raft else None,
        **{f'evidence_{name}_macro': sum(v[i] for v in values) / len(values) if values else None
           for i, name in enumerate(('precision', 'recall', 'f1'))},
    }
