"""Install order-specific batch preparation in the existing leased worker."""
import argparse
from pathlib import Path
import signal

import worker
from clip_order import DATA, baseline, permutation, runtime_settings
from journal import predictions
from study import read


def ordered_batch(rows, c, processor, engine, options, *, infer, o0):
    pending, records, results = [], {}, {}
    for row in rows:
        uid = row['uid']
        other, record = permutation(row, c['clip_order'])
        records[uid] = record
        if c['clip_order'] in ('G1', 'GL') and not record['gold_positions']:
            ref = o0[uid]
            if (ref['video_id'], ref['gold_answer']) != (row['video_id'], row['answer']):
                raise ValueError(f'{uid}: O0 metadata mismatch')
            results[uid] = dict(ref, prediction_source='O0')
        else:
            pending.append(other)
    if pending:
        for result in infer(pending, c, processor, engine, options):
            results[result['uid']] = dict(result, prediction_source='inference')
    for uid, record in records.items():
        if results[uid]['evidence_order'] != record['evidence_order']:
            raise ValueError(f'{uid}: renderer order mismatch')
        results[uid].update(record)
    return [results[r['uid']] for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('lock_fd', type=int)
    args = parser.parse_args()
    c = read(args.out/'run_config.json')
    _, model, condition = c['variant'].split('-')
    ref = baseline(model)
    o0 = predictions(ref/'predictions.jsonl') if condition in ('G1', 'GL') else {}
    archive_runtime = read(ref/'run_config.json')['runtime']
    loader, infer = worker.load_model, worker.infer_batch

    def checked_model(cfg):
        loaded = loader(cfg)
        if runtime_settings(loaded[-1]) != runtime_settings(archive_runtime):
            raise ValueError(f'{ref}: inference runtime changed')
        return loaded

    def interrupted(*_):
        raise KeyboardInterrupt()

    if c['dataset'] != DATA or c['clip_order'] != condition:
        raise ValueError('Order worker config mismatch')
    worker.load_model = checked_model
    worker.infer_batch = lambda *args: ordered_batch(*args, infer=infer, o0=o0)
    signal.signal(signal.SIGTERM, interrupted)
    worker.execute(args.out, args.lock_fd)


if __name__ == '__main__':
    main()
