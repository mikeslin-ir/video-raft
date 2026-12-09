"""Run the frozen Stage A worker with the retrained adapter's D1 replay reference."""
from pathlib import Path
import runpy
import sys

from journal import predictions
from study import HERE, read


def d1_reference(out):
    cfg = read(out/'run_config.json')
    name = out.parent.name.removeprefix('scores-')
    reference = out.parent.parent/name/'D1'
    if not reference.exists():
        return None
    if read(reference/'status.json')['state'] != 'complete':
        raise ValueError(f'Incomplete D1 parity reference {reference}')
    other = read(reference/'run_config.json')
    if (other['variant'] != name or other['no_evidence'] or
            any(other[k] != cfg[k] for k in ('adapter', 'adapter_sha256', 'input_sha256'))):
        raise ValueError(f'Mismatched D1 parity reference {reference}')
    path = reference/'predictions.jsonl'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def configure_replay(out):
    if out.name == 'D1':
        import scoring
        path = d1_reference(out)
        if path is None:
            scoring.diagnose_disagreement = lambda *args: None
        else:
            archived = predictions(path)
            scoring.archived_d1 = lambda: archived


if __name__ == '__main__':
    configure_replay(Path(sys.argv[1]))
    # Reuse the worker CLI, including its inherited leases and signal handler.
    runpy.run_path(str(HERE/'worker.py'), run_name='__main__')
