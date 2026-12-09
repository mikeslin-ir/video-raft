"""Shared, dependency-free caption audit and durable JSON helpers."""
import collections
import hashlib
import json
import os
from pathlib import Path
import re


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path):
    path = Path(path)
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'Malformed JSON: {path}:{number}') from exc


def quality_issues(text):
    """Screen textual degeneration; passing does not establish visual accuracy."""
    if not isinstance(text, str) or not text.strip():
        return ['empty_caption']
    words = re.findall(r'\w+', text.lower())
    issues = []
    if len(words) < 8:
        issues.append('under_8_words')
    if len(words) > 350:
        issues.append('over_350_words')
    sentences = [tuple(re.findall(r'\w+', s.lower()))
                 for s in re.split(r'(?<=[.!?。！？])\s+', text)]
    counts = collections.Counter(s for s in sentences if len(s) >= 5)
    if max(counts.values(), default=0) >= 3:
        issues.append('repeated_sentence')
    grams = collections.Counter(tuple(words[i:i+10]) for i in range(len(words)-9))
    if max(grams.values(), default=0) >= 4:
        issues.append('repeated_10gram')
    if re.search(r'([^\s])\1{15,}', text):
        issues.append('repeated_characters')
    if text.rstrip()[-1] not in '.!?。！？\"\u201d\u2019\'':
        issues.append('unfinished_ending')
    return issues
