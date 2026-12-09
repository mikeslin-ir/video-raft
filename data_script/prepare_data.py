"""Extract MERIT JPEG windows or construct training evidence from retrieval exports.

Uses completed question exports to preserve their exact video-level split.
Example construction requires no model inference, keys, or source-video decoding.
Semantic negatives reuse cached simple-retriever caption embeddings.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.construct_evidence import frame_evidence, read_jsonl, atomic_json, digest
from utils.data import load_examples
from utils.retrieval import _write_jsonl_atomic


def seeded_rng(seed, uid, purpose):
    digest = hashlib.sha256(f'{seed}:{uid}:{purpose}'.encode()).digest()
    return random.Random(int.from_bytes(digest[:8], 'big'))


def load_pool(path):
    by_video, by_id = {}, {}
    for clip in read_jsonl(path):
        cid = clip['clip_id']
        if cid in by_id:
            raise ValueError(f'Duplicate pool clip ID: {cid}')
        if clip.get('media_type') != 'frames' or not clip.get('frame_files'):
            raise ValueError(f'Expected native JPEG pool: {cid}')
        if not isinstance(clip.get('caption'), str) or not clip['caption'].strip():
            raise ValueError(f'Missing caption: {cid}')
        by_id[cid] = clip
        by_video.setdefault(clip['video_id'], []).append(clip)
    for clips in by_video.values():
        clips.sort(key=lambda c: (c['start_time'], c['clip_id']))
    return by_video, by_id


def eligibility(row, clips, num_evidence):
    gold = row.get('gold_evidence_ids')
    if gold is None:
        raise ValueError(f"{row['uid']}: missing gold_evidence_ids")
    if len(set(gold)) != len(gold):
        raise ValueError(f"{row['uid']}: duplicate gold IDs")
    known = {c['clip_id'] for c in clips}
    if set(gold) - known:
        raise ValueError(f"{row['uid']}: gold IDs missing from this video's pool")
    if not gold:
        return 'no_gold'
    if len(gold) > num_evidence:
        return 'gold_exceeds_budget'
    if len(clips) < num_evidence:
        return 'insufficient_same_video_clips'
    return None


MODES = ('answer-only', 'random-negative', 'retriever-aware', 'temporal-negative', 'semantic-negative')


class SemanticCache:
    """Read content-addressed simple-caption embeddings, one video at a time."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / 'retrieval_config.json').read_text())
        if self.config['retriever'] != 'simple':
            raise ValueError('Semantic negatives require a simple retriever embedding cache')
        self.key = None
        self.vectors = None

    def get(self, clips):
        import numpy as np
        texts = [f"Video clip evidence.\nTimestamp: {c['timestamp']}\nVisual caption: {c['caption']}"
                 for c in clips]
        key = digest(['simple', self.config['embedding_model'], self.config['embedding_max_length'], texts])
        if key != self.key:
            path = self.directory / 'embeddings' / f'{key}.npy'
            matrix = np.load(path, allow_pickle=False).astype('float32')
            if matrix.ndim != 2 or matrix.shape[0] != len(clips) or not np.isfinite(matrix).all():
                raise ValueError(f'Invalid embedding cache: {path}')
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if (norms <= 0).any():
                raise ValueError(f'Zero embedding in {path}')
            self.vectors = matrix / norms
            self.key = key
        return self.vectors


def select_negatives(row, clips, count, seed, mode, semantic_cache=None):
    gold = set(row['gold_evidence_ids'])
    negatives = [c for c in clips if c['clip_id'] not in gold]
    metadata = {}
    if not count:
        return [], metadata
    if mode == 'random-negative':
        selected = seeded_rng(seed, row['uid'], 'random-negatives').sample(negatives, count)
    elif mode == 'retriever-aware':
        by_id = {c['clip_id']: c for c in clips}
        selected, seen = [], set()
        # Exported evidence is already in the retriever's display/rank order.
        for item in row['evidence']:
            cid = item['clip_id']
            if cid not in by_id:
                raise ValueError(f"{row['uid']}: retrieved clip outside video pool: {cid}")
            if cid not in gold and cid not in seen:
                seen.add(cid)
                selected.append(by_id[cid])
        selected = selected[:count]
    elif mode == 'temporal-negative':
        positives = [c for c in clips if c['clip_id'] in gold]
        for c in negatives:
            distance, matched = min((abs((c['start_time'] + c['end_time'] -
                g['start_time'] - g['end_time']) / 2), g['clip_id']) for g in positives)
            metadata[c['clip_id']] = dict(temporal_distance_seconds=distance, matched_gold_clip_id=matched)
        selected = sorted(negatives, key=lambda c: (metadata[c['clip_id']]['temporal_distance_seconds'],
                                                   c['start_time'], c['clip_id']))[:count]
    elif mode == 'semantic-negative':
        import numpy as np
        if semantic_cache is None:
            raise ValueError('Semantic negatives require --semantic-cache-dir')
        matrix = semantic_cache.get(clips)
        gold_indices = [i for i,c in enumerate(clips) if c['clip_id'] in gold]
        for i,c in enumerate(clips):
            if c['clip_id'] in gold:
                continue
            scores = matrix[i] @ matrix[gold_indices].T
            match = int(np.argmax(scores))
            metadata[c['clip_id']] = dict(semantic_similarity=float(scores[match]),
                                         matched_gold_clip_id=clips[gold_indices[match]]['clip_id'])
        selected = sorted(negatives, key=lambda c: (-metadata[c['clip_id']]['semantic_similarity'],
                                                   c['start_time'], c['clip_id']))[:count]
    else:
        raise ValueError(f'Unsupported construction mode: {mode}')
    return selected, metadata


def construct_training_row(row, clips, num_evidence, seed, frames_per_clip,
                           mode="random-negative", semantic_cache=None, gold_absent=False):
    reason = eligibility(row, clips, num_evidence)
    if reason:
        raise ValueError(f"{row['uid']}: {reason}")
    gold = set(row['gold_evidence_ids'])
    selected = [] if gold_absent else [c for c in clips if c['clip_id'] in gold]
    if len(clips) - len(gold) < num_evidence - len(selected):
        raise ValueError(f"{row['uid']}: insufficient_non_gold_clips")
    negatives, metadata = select_negatives(row, clips, num_evidence-len(selected), seed, mode, semantic_cache)
    if len(selected) + len(negatives) != num_evidence:
        raise ValueError(f"{row['uid']}: insufficient_retrieved_negatives")
    selected += negatives
    seeded_rng(seed, row['uid'], 'evidence-order').shuffle(selected)
    evidence = []
    for position, clip in enumerate(selected, 1):
        item = frame_evidence(clip, position, frames_per_clip)
        item['is_gold'] = clip['clip_id'] in gold
        if not item['is_gold']:
            item['negative_type'] = mode.removesuffix('-negative')
            item.update(metadata.get(clip['clip_id'], {}))
        evidence.append(item)
    # Remove representations/labels tied to the old candidate ordering. Training
    # derives answer-only or RAFT targets from the new displayed order.
    record = {k:v for k,v in row.items() if k not in {
        'evidence','round_history','candidates','prompt','messages','target',
        'evidence_order','evidence_labels','generation_policy','construction_version',
        'summary_schema_policy'}}
    output = {**record, 'evidence': evidence, 'round_history': [],
              'evidence_construction': mode, 'negative_sampling_seed': seed}
    if gold_absent:
        output['gold_absent'] = True
    return output


def plan_gold_absence(rows, by_video, num_evidence, probability, seed):
    """One mode-independent cohort and exact absence quota; never drop failed draws."""
    eligible, absent_eligible, reasons = [], [], {}
    seen = set()
    for row in rows:
        uid = row['uid']
        if uid in seen:
            raise ValueError(f'Duplicate question ID: {uid}')
        seen.add(uid)
        if row.get('evidence_construction') in MODES[1:]:
            raise ValueError('Use an original retrieved dataset, not a negative-construction export')
        if row['split'] not in ('train', 'test'):
            raise ValueError(f"Unsupported split: {row['split']}")
        if row['video_id'] not in by_video:
            raise ValueError(f"Missing video pool: {row['video_id']}")
        if row['split'] != 'train':
            continue
        clips = by_video[row['video_id']]
        reason = eligibility(row, clips, num_evidence)
        if reason:
            reasons[uid] = reason
            continue
        # Retriever-aware is the restrictive mode. Apply its feasibility to all
        # four modes so the retained cohort and absent IDs are identical.
        ranked, _ = select_negatives(row, clips, num_evidence, seed, 'retriever-aware')
        required = num_evidence - len(row['gold_evidence_ids'])
        if len(ranked) < required:
            reasons[uid] = 'insufficient_retrieved_negatives'
            continue
        eligible.append(uid)
        if len(ranked) >= num_evidence:
            absent_eligible.append(uid)
    # Round to the closest integer, with half rounded upward.
    from decimal import Decimal, ROUND_HALF_UP
    target = int((Decimal(str(probability)) * len(eligible)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    if len(absent_eligible) < target:
        raise ValueError(f'Gold-absent quota impossible: need {target} of {len(eligible)} retained '
                         f'training questions for p={probability}, but only {len(absent_eligible)} '
                         'have enough retrieved non-gold clips. Lower p or supply deeper retrieved '
                         'evidence; no output was written.')
    # Sort before shuffling to make the plan independent of source iteration order.
    candidates = sorted(absent_eligible)
    seeded_rng(seed, 'shared-cohort', 'gold-absent-quota-v1').shuffle(candidates)
    absent = set(candidates[:target])
    plan = dict(sampling_policy='shared-quota-v1', quota_rounding='nearest_half_up',
                retained_train=len(eligible), gold_absent_eligible=len(absent_eligible),
                gold_absent_target=target, train_ids_sha256=digest(sorted(eligible)),
                gold_absent_ids_sha256=digest(sorted(absent)))
    return absent, reasons, plan


def construct_dataset(rows, pool, args):
    by_video, by_id = pool
    mode = getattr(args, 'example_mode', 'random-negative')
    probability = getattr(args, 'gold_absent_probability', 0.0)
    if not 0 <= probability <= 1:
        raise ValueError('gold-absent probability must be between 0 and 1')
    if probability and mode == 'answer-only':
        raise ValueError('Gold-absent sampling requires a negative construction mode')
    absent_ids, reasons, plan = (plan_gold_absence(rows, by_video, args.num_evidence, probability, args.seed)
                                 if mode != 'answer-only' else (set(), {}, {}))
    absent_requested = len(absent_ids)
    semantic_cache = SemanticCache(args.semantic_cache_dir) if mode == 'semantic-negative' else None
    result, excluded, selected_paths = [], [], set()
    for row in rows:
        if row.get('evidence_construction') in MODES[1:]:
            raise ValueError('Use an original retrieved dataset, not a negative-construction export')
        if row['split'] not in ('train','test'):
            raise ValueError(f"Unsupported split: {row['split']}")
        clips = by_video.get(row['video_id'])
        if not clips:
            raise ValueError(f"Missing video pool: {row['video_id']}")
        # Test evidence remains exactly as retrieved, even when its count differs
        # from the training budget. Never inject gold into evaluation rows.
        if row['split'] == 'train' and mode != 'answer-only':
            reason = reasons.get(row['uid'])
            gold_absent = row['uid'] in absent_ids
            if reason:
                excluded.append(dict(uid=row['uid'],video_id=row['video_id'],reason=reason,
                                     gold_count=len(row['gold_evidence_ids']),pool_size=len(clips),
                                     **({'gold_absent_requested': True} if gold_absent else {})))
                continue
            output = construct_training_row(row, clips, args.num_evidence, args.seed, args.frames_per_clip, mode, semantic_cache, gold_absent)
            if probability:
                output.update(gold_absent=bool(gold_absent), gold_absent_probability=probability)
        else:
            output = row
        for item in output['evidence']:
            clip = by_id.get(item['clip_id'])
            if clip is None or clip['video_id'] != row['video_id']:
                raise ValueError(f"{row['uid']}: invalid evidence clip {item['clip_id']}")
            if not item.get('frame_paths'):
                raise ValueError('Source examples must use the current JPEG evidence schema')
            for path in item['frame_paths']:
                if path not in selected_paths:
                    if Path(path).suffix.lower() not in ('.jpg','.jpeg') or not Path(path).is_file():
                        raise ValueError(f'Missing JPEG: {path}')
                    selected_paths.add(path)
        result.append(output)
    counts = Counter(r['split'] for r in result)
    absent_count = sum(bool(r.get('gold_absent')) for r in result if r['split'] == 'train')
    report = dict(**plan, gold_absent_probability=probability, gold_absent_requested=absent_requested,
        gold_absent_train=absent_count, gold_present_train=counts['train']-absent_count,
        gold_absent_fraction=absent_count/counts['train'] if counts['train'] else 0.0,
        example_mode=mode, semantic_cache_dir=str(getattr(args, "semantic_cache_dir", "")),
        source_questions=len(rows),output_questions=len(result),
        train=counts['train'],test=counts['test'],excluded_train=len(excluded),
        exclusions=dict(Counter(r['reason'] for r in excluded)),num_evidence=args.num_evidence,
        frames_per_clip=args.frames_per_clip,seed=args.seed,invalid_policy=args.invalid_policy,
        test_policy='preserve_retrieved_rows',split_policy='preserve_source_split',
        ready=bool(counts['train']) and (not excluded or args.invalid_policy=='skip'))
    return result, excluded, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['examples', 'extract-frames'], default='examples')
    ap.add_argument('--dataset', choices=['cgbench', 'lvbench'])
    ap.add_argument('--data-dir', type=Path, help='native dataset directory for extract-frames')
    ap.add_argument('--workers', type=int, default=4, help='parallel video extraction workers')
    ap.add_argument('--overwrite-frames', action='store_true')
    ap.add_argument('--example-mode', choices=MODES, default='random-negative')
    ap.add_argument('--semantic-cache-dir', type=Path, help='simple_frames directory; defaults beside source-data')
    ap.add_argument('--source-data', type=Path, help='completed retrieval all.jsonl')
    ap.add_argument('--evidence-pool', type=Path, help='defaults beside source-data')
    ap.add_argument('--out', type=Path, required=True, help='new or empty output directory')
    ap.add_argument('--num-evidence', type=int, default=8)
    ap.add_argument('--frames-per-clip', type=int, default=6)
    ap.add_argument('--gold-absent-probability', '--p', type=float, default=0.0,
                    help='target gold-absent fraction of the shared retained cohort (0..1; nearest integer quota)')
    ap.add_argument('--seed', type=int, default=0, help='sampling/shuffle seed; does not change splits')
    ap.add_argument('--invalid-policy', choices=['error','skip'], default='error',
                    help='handle no gold, too many gold clips, or insufficient negative candidates')
    ap.add_argument('--validate-only', action='store_true', help='report eligibility without writing files')
    args = ap.parse_args(argv)
    if not 0 <= args.gold_absent_probability <= 1:
        ap.error('--gold-absent-probability must be between 0 and 1')
    if args.gold_absent_probability and (args.stage != 'examples' or args.example_mode == 'answer-only'):
        ap.error('gold-absent sampling requires examples with a negative construction mode')
    if args.stage == 'extract-frames':
        if not args.dataset or not args.data_dir:
            ap.error('extract-frames requires --dataset and --data-dir')
        if args.workers < 1:
            ap.error('--workers must be positive')
        if args.source_data or args.validate_only:
            ap.error('--source-data and --validate-only apply only to examples')
        from utils.frame_preparation import extract_dataset
        return extract_dataset(args)
    if args.source_data is None:
        ap.error('examples requires --source-data')
    if args.data_dir or args.overwrite_frames:
        ap.error('--data-dir and --overwrite-frames require --stage extract-frames')
    if min(args.num_evidence,args.frames_per_clip) < 1:
        ap.error('evidence/frame counts must be positive')
    args.source_data = args.source_data.expanduser().resolve()
    args.semantic_cache_dir = (args.semantic_cache_dir or args.source_data.parent).expanduser().resolve()
    args.evidence_pool = (args.evidence_pool or args.source_data.parent/'evidence_pool.jsonl').expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if args.out in (args.source_data.parent,args.evidence_pool.parent):
        ap.error('output must be separate from the source data/pool directory')
    rows = load_examples(args.source_data)
    result, excluded, report = construct_dataset(rows, load_pool(args.evidence_pool), args)
    print(json.dumps(report,indent=2),flush=True)
    if args.validate_only:
        return 0 if report['ready'] else 2
    if not report['ready']:
        raise ValueError('Dataset is not ready; inspect validation, adjust --num-evidence, or explicitly select --invalid-policy skip')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.construction.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any(p.name != '.construction.lock' for p in args.out.iterdir()):
            raise ValueError('Output directory must be new or empty')
        for split in ('all','train','test'):
            _write_jsonl_atomic([r for r in result if split=='all' or r['split']==split],args.out/f'{split}.jsonl')
        _write_jsonl_atomic(excluded,args.out/'excluded_train.jsonl')
        _write_jsonl_atomic([dict(uid=r['uid'], gold_absent=bool(r.get('gold_absent')))
                             for r in result if r['split']=='train'], args.out/'training_assignments.jsonl')
        def file_hash(path):
            h=hashlib.sha256()
            with path.open('rb') as source:
                for chunk in iter(lambda:source.read(1024*1024),b''):h.update(chunk)
            return h.hexdigest()
        atomic_json(args.out/'construction_report.json',dict(report,source_data=str(args.source_data),
            source_sha256=file_hash(args.source_data),evidence_pool=str(args.evidence_pool),
            pool_sha256=file_hash(args.evidence_pool)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
