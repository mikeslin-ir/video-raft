"""One writer per job. An atomic snapshot commits all rows of a finished batch."""
import json
from study import atomic


def predictions(path, repair=False):
    records = {}
    dirty = False
    if path.exists():
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    dirty = True
                    break
                row = json.loads(line)
                uid = str(row['uid'])
                if uid in records:
                    if row != records[uid]:
                        raise ValueError(f'{path}: conflicting predictions for {uid}')
                    dirty = True
                records[uid] = row
    if repair and dirty:
        atomic(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records.values()))
    return records


def commit_batch(path, committed, batch):
    """Single writer under job.lock. Rename one fsynced snapshot for the whole batch."""
    additions = {str(row['uid']): row for row in batch}
    if len(additions) != len(batch) or additions.keys() & committed.keys():
        raise ValueError('Duplicate prediction UID in batch commit')
    records = list(committed.values()) + list(batch)
    atomic(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    committed.update(additions)
