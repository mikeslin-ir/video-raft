"""Build gold-clip inputs for oracle QA training or evaluation from the full caption/JPEG pool."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.data import load_examples
from scripts.construct_evidence import frame_evidence


def temporal_score(clip, intervals):
    """Maximum interval IoU; point annotations use containment score 1/0."""
    scores = []
    a, b = clip['start_time'], clip['end_time']
    for start, end in intervals:
        if start == end:
            scores.append(float(a <= start < b))
        else:
            intersection = max(0, min(b, end) - max(a, start))
            scores.append(intersection / (b - a + end - start - intersection))
    return max(scores, default=0.0)


def apply_override(row, pool, overrides):
    correction = overrides.get(row['uid'])
    if correction is None:
        return row
    if correction['video_id'] != row['video_id']:
        raise ValueError('annotation override video mismatch')
    intervals = correction['clue_intervals']
    gold = [c['clip_id'] for c in pool.values()
            if c['video_id'] == row['video_id'] and temporal_score(c, intervals) > 0]
    if not gold:
        raise ValueError('annotation override matches no clips')
    result = {**row, 'clue_intervals': intervals, 'gold_evidence_ids': gold,
              'annotation_override': correction}
    if 'gold_clip_ids' in result:
        result['gold_clip_ids'] = gold
    return result


def oracle_row(row, pool, max_evidence=8, frames_per_clip=6):
    if not 1 <= max_evidence <= 8 or frames_per_clip < 1:
        raise ValueError('require 1-8 evidence clips and positive frames per clip')
    if 'gold_evidence_ids' not in row:
        raise ValueError(f"{row['uid']}: missing gold annotations")
    gold = row['gold_evidence_ids']
    if not gold:
        return None
    clips = []
    for key in gold:
        if key not in pool:
            raise ValueError(f"{row['uid']}: gold clip missing from pool: {key}")
        clip = pool[key]
        if clip['video_id'] != row['video_id']:
            raise ValueError(f"{row['uid']}: gold clip belongs to another video: {key}")
        clips.append(clip)
    intervals = row.get('clue_intervals')
    if not intervals:
        raise ValueError(f"{row['uid']}: gold clips require reference intervals for IoU ranking")
    clips.sort(key=lambda c: (-temporal_score(c, intervals), c['start_time'], c['clip_id']))
    evidence = [frame_evidence(c, i + 1, frames_per_clip) for i, c in enumerate(clips[:max_evidence])]
    for item, clip in zip(evidence, clips):
        item['oracle_temporal_score'] = temporal_score(clip, intervals)
    for item in evidence:
        if not item['caption'].strip():
            raise ValueError(f"{row['uid']}: empty gold caption")
        for path in item['frame_paths']:
            if not Path(path).is_file():
                raise ValueError(f"{row['uid']}: missing gold JPEG: {path}")
    # Reuse candidate formatting, but never carry retrieved summaries or targets
    # into an oracle prompt. Gold labels and answers remain scoring metadata only.
    result = {k: v for k, v in row.items() if k not in {
        'evidence', 'round_history', 'candidates', 'prompt', 'messages', 'target',
        'evidence_order', 'evidence_labels', 'gold_absent', 'evidence_construction'}}
    result.update(retriever='simple', evidence_source='oracle-full-pool', evidence=evidence,
                  oracle_gold_count=len(gold), oracle_truncated=len(gold) > max_evidence)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split')
    ap.add_argument('--annotation-overrides', help='JSON keyed by question UID; preserves original source annotations')
    ap.add_argument('--max-evidence', type=int, choices=range(1, 9), default=8)
    ap.add_argument('--frames-per-clip', type=int, default=6)
    args = ap.parse_args(argv)
    destination = Path(args.out)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('output directory must be empty')
    pool = {}
    with open(args.pool) as stream:
        for line in stream:
            clip = json.loads(line)
            if clip['clip_id'] in pool:
                raise ValueError('duplicate pool clip ID')
            pool[clip['clip_id']] = clip
    rows = load_examples(args.data, split=args.split)
    overrides = json.loads(Path(args.annotation_overrides).read_text()) if args.annotation_overrides else {}
    outputs, matched, excluded = [], [], []
    for row in rows:
        row = apply_override(row, pool, overrides)
        output = oracle_row(row, pool, args.max_evidence, args.frames_per_clip)
        if output is None:
            excluded.append(dict(uid=row['uid'], reason='no_gold_annotations'))
        else:
            outputs.append(output)
            matched.append(row)
    if not outputs:
        raise ValueError('no oracle-eligible questions')
    report = dict(**vars(args), source_questions=len(rows), oracle_questions=len(outputs),
                  excluded_questions=len(excluded), truncated_questions=sum(r['oracle_truncated'] for r in outputs),
                  evidence_counts=sorted({len(r['evidence']) for r in outputs}),
                  selection='descending maximum temporal IoU across reference intervals; start time then clip ID break ties',
                  point_annotation_policy='containment score 1/0; not duration IoU',
                  applied_annotation_overrides=overrides,
                  empty_gold_policy='exclude and record; never substitute distractors',
                  data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                  pool_sha256=hashlib.sha256(Path(args.pool).read_bytes()).hexdigest())
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in [('all.jsonl', outputs), ('matched_retrieved.jsonl', matched), ('excluded.jsonl', excluded)]:
        (destination / name).write_text(''.join(json.dumps(r) + '\n' for r in records))
    (destination / 'construction_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
