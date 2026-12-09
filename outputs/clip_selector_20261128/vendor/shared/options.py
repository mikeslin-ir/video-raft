"""Option order maps displayed index to original index."""
import re


def permute(row, order):
    labels = sorted(row['options'])
    if sorted(order) != list(range(len(labels))):
        raise ValueError('invalid option permutation')
    if list(order) == sorted(order):
        return row
    # Some historical rows include choices in the question itself.
    question = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*', row['question'], maxsplit=1)[0].rstrip()
    options = {labels[i]: row['options'][labels[j]] for i, j in enumerate(order)}
    query = question + '\n' + '\n'.join(f'({k}) {v}' for k,v in options.items())
    return dict(row, question=question, options=options, retrieval_query=query,
                answer=labels[order.index(labels.index(row['answer']))])


def shifts(n):
    return [i*n//4 for i in range(4)] if n in (7, 8) else list(range(n))


def rotation(n, shift):
    return [(i+shift) % n for i in range(n)]


def label_ids(tokenizer, labels):
    prefix = tokenizer.encode('Answer:', add_special_tokens=False)
    result = []
    for label in labels:
        full = tokenizer.encode('Answer: '+label, add_special_tokens=False)
        if full[:-1] != prefix or tokenizer.decode(full[-1:]) != ' '+label:
            raise ValueError(f'{label}: expected one token after Answer:')
        result.append(full[-1])
    return result
