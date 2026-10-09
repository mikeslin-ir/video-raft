"""Rescore saved generations against their original dataset, without model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import load_examples
from utils.metrics import parse_output, score


def rescore(run_dir, out):
    source, destination = Path(run_dir).resolve(), Path(out).resolve()
    config = json.loads((source / 'run_config.json').read_text())
    data_path = Path(config['data'])
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != config['input_sha256']:
        raise ValueError('dataset checksum differs from the original inference run')
    examples = load_examples(data_path, config.get('expected_evidence'), config.get('split'))
    if config.get('limit'):
        examples = examples[:config['limit']]
    by_uid = {row['uid']: row for row in examples}
    predictions_path = source / 'predictions.jsonl'
    rows = [json.loads(line) for line in predictions_path.read_text().splitlines() if line.strip()]
    uids = [row['uid'] for row in rows]
    if len(set(uids)) != len(uids) or set(uids) != set(by_uid):
        raise ValueError('predictions must contain each selected dataset UID exactly once')
    rescored = []
    for row in rows:
        example = by_uid[row['uid']]
        if row.get('gold_answer') != example.get('answer'):
            raise ValueError(f"gold answer differs for {row['uid']}")
        mode = row.get('mode', config['mode'])
        parsed = parse_output(row['raw_output'], example['options'], row['evidence_order'], mode)
        rescored.append({**row, **parsed,
                         'correct': parsed['prediction'] == example['answer']
                         if example.get('answer') is not None else None})
    metrics = score(rescored)
    # A fresh directory protects both the original run and previous rescoring.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rescored))
    (destination / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    (destination / 'rescore_config.json').write_text(json.dumps({
        'source_run': str(source),
        'source_predictions_sha256': hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        'original_run_config': config,
        'parser_policy': 'letter_or_verified_option_text_v1',
        'format_policy': 'exact Answer: X after stripping surrounding whitespace',
        'model_rerun': False,
    }, indent=2) + '\n')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--out', required=True, help='new output directory')
    args = parser.parse_args()
    try:
        print(json.dumps(rescore(args.run_dir, args.out), indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
