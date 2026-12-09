"""Prepared-data contract: one question and its retrieved evidence per JSONL row."""
import json
import re
from pathlib import Path


def question_options(row):
    """Extract line-separated choices without altering the original question text."""
    embedded = {}
    current = None
    for line in row['question'].splitlines():
        match = re.match(r'^\s*(?:\(([A-Z])\)|([A-Z])[.)])\s*(.*)$', line)
        if match:
            current = match.group(1) or match.group(2)
            if current in embedded:
                raise ValueError(f'duplicate embedded option {current}')
            embedded[current] = match.group(3).strip()
        elif current is not None and line.strip():
            embedded[current] += ' ' + line.strip()
    explicit = row.get('options')
    if embedded and explicit is not None:
        if not isinstance(explicit, dict) or {
            k: ' '.join(v.split()) if isinstance(v, str) else v for k, v in explicit.items()
        } != {k: ' '.join(v.split()) for k, v in embedded.items()}:
            raise ValueError('explicit options conflict with choices embedded in question')
    return (embedded if embedded else explicit), bool(embedded)


def load_examples(path, expected_evidence=None, split=None, *, allow_empty_evidence=False):
    examples, seen, video_splits = [], set(), {}
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('record must be an object')
            for key in ('uid', 'video_id', 'question'):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f'{key} must be a nonempty string')
            if row['uid'] in seen:
                raise ValueError(f"duplicate uid: {row['uid']}")
            seen.add(row['uid'])
            options, _ = question_options(row)
            row['options'] = options
            if not isinstance(options, dict) or not 2 <= len(options) <= 26:
                raise ValueError('options must map consecutive uppercase letters to text')
            if sorted(options) != [chr(65 + i) for i in range(len(options))]:
                raise ValueError('option labels must be consecutive, beginning with A')
            if any(not isinstance(v, str) or not v.strip() for v in options.values()):
                raise ValueError('option text must be nonempty')
            if row.get('answer') is not None and row['answer'] not in options:
                raise ValueError('answer must be a valid option label')
            evidence = row.get('evidence')
            if not isinstance(evidence, list) or (not evidence and not allow_empty_evidence):
                raise ValueError('evidence must be a nonempty list')
            if expected_evidence is not None and len(evidence) != expected_evidence:
                raise ValueError(f'expected {expected_evidence} evidence items')
            clip_ids = set()
            for item in evidence:
                if not isinstance(item, dict):
                    raise ValueError('evidence items must be objects')
                if 'text' in item:
                    raise ValueError('evidence.text is not supported; use evidence.caption')
                for key in ('clip_id', 'timestamp', 'caption'):
                    if not isinstance(item.get(key), str) or not item[key].strip():
                        raise ValueError(f'evidence.{key} must be a nonempty string')
                if item['clip_id'] in clip_ids:
                    raise ValueError('duplicate clip_id within question')
                clip_ids.add(item['clip_id'])
            if 'gold_clip_ids' in row:
                if 'gold_evidence_ids' in row and row['gold_evidence_ids'] != row['gold_clip_ids']:
                    raise ValueError('gold_clip_ids conflicts with gold_evidence_ids')
                row['gold_evidence_ids'] = row['gold_clip_ids']
            if 'gold_evidence_ids' in row:
                gold = row['gold_evidence_ids']
                if not isinstance(gold, list) or any(not isinstance(x, str) or not x.strip() for x in gold):
                    raise ValueError('gold_evidence_ids must be a list of nonempty clip ID strings')
                if len(set(gold)) != len(gold):
                    raise ValueError('gold_evidence_ids must be unique')
            categories = row.get('question_type', [])
            if not isinstance(categories, list) or any(not isinstance(x, str) for x in categories):
                raise ValueError('question_type must be a list of strings')
            if 'split' in row:
                if not isinstance(row['split'], str) or not row['split']:
                    raise ValueError('split must be a nonempty string')
                video_splits.setdefault(row['video_id'], set()).add(row['split'])
            examples.append(row)
        except (ValueError, TypeError) as error:
            raise ValueError(f'line {line_number}: {error}') from error
    if any(len(splits) > 1 for splits in video_splits.values()):
        raise ValueError('a video occurs in multiple splits')
    examples = [r for r in examples if split is None or r.get('split') == split]
    if not examples:
        raise ValueError('no examples selected')
    return examples
