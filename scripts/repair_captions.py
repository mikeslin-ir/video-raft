"""Audit completed frame captions; regenerate flagged clips into separate outputs.

Never writes into the source checkpoint or caption directories. Run one repair
process per repair directory. Textual checks are not a factuality guarantee.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import time

try:
    from .caption_quality import atomic_json, append_jsonl, fingerprint, read_jsonl, quality_issues
    from .merit_captioning import frame_files, hhmmss
except ImportError:
    from caption_quality import atomic_json, append_jsonl, fingerprint, read_jsonl, quality_issues
    from merit_captioning import frame_files, hhmmss

PROMPT = '''Describe the visible content of these chronologically ordered images from one video segment.
Write one factual English paragraph covering the main subjects, setting, actions, and meaningful changes.
Describe each fact once. Summarize recurring actions rather than narrating every image.
For games or software, describe the main visible activity; do not inventory every interface label.
Describe text-heavy screens at a high level. Do not quote or transcribe labels, handwriting, code, filenames, or number sequences.
No audio or transcript is provided: do not invent speech or sounds.
Do not infer intentions, emotions, outcomes, or events that are not visibly supported.
Do not explain game mechanics or claim that a task succeeds. Avoid evaluative claims about efficiency, cleanliness, or atmosphere.
Aim for 50-120 words, but use just one or two sentences for a static view. Never pad the description to reach a length target.
Return only the paragraph, with no headings, lists, timestamps, or references to images or this clip.'''

MOLMO_PROMPT = '''Describe these chronologically ordered video frames in one factual English paragraph.
Cover the main subjects, actions, and scene changes across the beginning, middle, and end.
Describe each fact once; summarize repeated actions instead of narrating every frame.
Include only clearly readable on-screen text that is important to the action. If text is unclear, describe its presence without guessing or transcribing it. Do not list interface labels, code, URLs, or number sequences.
No audio is supplied. Do not invent speech, sounds, intentions, outcomes, or off-screen events.
Use 50-120 words, or fewer for a static scene. Finish the paragraph and stop. Return only the paragraph.'''


def decode_completion(tokens, tokenizer, eos_token_id):
    """Trim batched padding at the first EOS; never treat padding as completion."""
    ids = tokens.tolist() if hasattr(tokens, 'tolist') else list(tokens)
    eos = eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
    stop = next((i for i, token in enumerate(ids) if token in eos), None)
    if stop is not None:
        ids = ids[:stop+1]
    caption = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return caption, len(ids), 'eos' if stop is not None else 'length_or_other'


class GeneratedTextOnly:
    def __init__(self, processor, prompt_length):
        self.processor, self.prompt_length = processor, prompt_length

    def __call__(self, input_ids, scores):
        return self.processor(input_ids[:, self.prompt_length:], scores)


def repair_batches(pending, batch_size, overrides):
    batch = []
    for cid in pending:
        if cid in overrides:
            if batch:
                yield batch
                batch = []
            yield [cid]
        else:
            batch.append(cid)
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def generate_molmo_batch(model, processor, records, prompt, max_tokens, retry=False,
                         penalty=1.05, no_repeat_ngram_size=0):
    import gc
    import torch
    try:
        return _generate_molmo_batch(model, processor, records, prompt, max_tokens, retry,
                                    penalty, no_repeat_ngram_size)
    except torch.cuda.OutOfMemoryError:
        if len(records) == 1:
            raise
    # Leave the exception scope to release its traceback and GPU tensors.
    gc.collect()
    torch.cuda.empty_cache()
    middle = len(records)//2
    print(f'Repair CUDA OOM: splitting batch {len(records)} into {middle} and {len(records)-middle}', flush=True)
    return (generate_molmo_batch(model, processor, records[:middle], prompt, max_tokens, retry,
                                penalty, no_repeat_ngram_size)
            + generate_molmo_batch(model, processor, records[middle:], prompt, max_tokens, retry,
                                   penalty, no_repeat_ngram_size))


def _generate_molmo_batch(model, processor, records, prompt, max_tokens, retry=False,
                          penalty=1.05, no_repeat_ngram_size=0):
    import torch
    from PIL import Image
    from transformers import RepetitionPenaltyLogitsProcessor, NoRepeatNGramLogitsProcessor
    conversations = []
    for record in records:
        content = []
        for path in frame_files(record):
            with Image.open(path) as source:
                image = source.convert('RGB')
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            content.append(dict(type='image', image=image))
        content.append(dict(type='text', text=prompt))
        conversations.append([dict(role='user', content=content)])
    inputs = processor.apply_chat_template(conversations, tokenize=True, padding=True,
                add_generation_prompt=True, return_tensors='pt', return_dict=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    # Molmo uses negative image placeholder IDs in the prompt. The generic
    # prompt-wide repetition penalty would gather those as vocabulary indices.
    # Apply it only to generated text, after the padded multimodal prompt.
    kwargs = dict(max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.0,
                  logits_processor=[RepetitionPenaltyLogitsProcessor(
                      penalty, prompt_ignore_length=inputs['input_ids'].shape[1])])
    if no_repeat_ngram_size:
        kwargs['logits_processor'].append(GeneratedTextOnly(
            NoRepeatNGramLogitsProcessor(no_repeat_ngram_size), inputs['input_ids'].shape[1]))
    if retry:
        kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    return [decode_completion(r[inputs['input_ids'].shape[1]:], processor.tokenizer,
                              model.generation_config.eos_token_id) for r in output]


def load_sources(data_dir):
    manifest = {}
    for row in read_jsonl(data_dir / 'evidence_pool.jsonl'):
        cid = row['clip_id']
        if cid in manifest:
            raise ValueError(f'Duplicate manifest clip: {cid}')
        manifest[cid] = row
    paths = sorted(data_dir.glob('merit_captions.shard_*.jsonl'))
    if not paths:
        paths = [data_dir / 'merit_captions.jsonl']
    rows = {}
    signatures = set()
    for path in paths:
        before = (path.stat().st_size, path.stat().st_mtime_ns)
        for row in read_jsonl(path):
            cid = row['clip_id']
            if cid not in manifest:
                raise ValueError(f'Unknown clip: {cid}')
            if row.get('status') != 'complete':
                continue
            if cid in rows and rows[cid] != row:
                raise ValueError(f'Conflicting duplicate caption: {cid}')
            for key in ('video_id', 'frame_path', 'start_time', 'end_time'):
                if row.get(key) != manifest[cid].get(key):
                    raise ValueError(f'Manifest mismatch: {cid}/{key}')
            rows[cid] = row
            signatures.add(row.get('caption_config'))
        if before != (path.stat().st_size, path.stat().st_mtime_ns):
            raise RuntimeError('Caption source is still changing; wait for captioning to finish.')
    if len(signatures) > 1:
        raise ValueError('Source contains multiple caption configurations; select a coherent run.')
    return manifest, rows


def generate_one(model, processor, record, prompt, max_tokens, retry=False):
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    content = []
    for path in frame_files(record):
        with Image.open(path) as source:
            image = source.convert('RGB')
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        content.append({'type': 'image', 'image': image})
    content.append({'type': 'text', 'text': prompt})
    conversation = [{'role': 'user', 'content': content}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(conversation, image_patch_size=16)[:2]
    inputs = processor(text=[text], images=images, videos=videos,
                       padding=True, return_tensors='pt').to(model.device)
    kwargs = dict(max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.05)
    if retry:
        kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    tokens = output[0, inputs.input_ids.shape[1]:]
    caption = processor.decode(tokens, skip_special_tokens=True).strip()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    ended = bool(len(tokens) and int(tokens[-1]) in eos)
    return caption, len(tokens), 'eos' if ended else 'length_or_other'


def publish(root, manifest, sources, accepted, flagged, source_hash):
    selected = {}
    unresolved = []
    for cid, record in manifest.items():
        if cid in accepted:
            selected[cid] = {**record, **accepted[cid], 'status': 'complete', 'repaired': True}
        elif cid in sources and cid not in flagged:
            selected[cid] = {**sources[cid], 'repaired': False}
        else:
            unresolved.append(cid)
    path = root / 'repaired_captions.jsonl'
    temp = path.with_suffix('.jsonl.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        for cid in sorted(selected):
            stream.write(json.dumps(selected[cid], ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    videos = collections.defaultdict(list)
    for record in manifest.values():
        videos[record['video_id']].append(record)
    exported = 0
    for vid, records in videos.items():
        if vid in ('.', '..') or '/' in vid or '\\' in vid:
            raise ValueError(f'Invalid video ID: {vid}')
        path = root / 'captions_repaired' / f'{vid}.json'
        if any(r['clip_id'] not in selected for r in records):
            # Never leave a stale complete export after settings/input changes.
            path.unlink(missing_ok=True)
            continue
        rows = []
        for r in sorted(records, key=lambda r: float(r['start_time'])):
            item = selected[r['clip_id']]
            rows.append(dict(clip_id=r['clip_id'], start_time=hhmmss(r['start_time']),
                             end_time=hhmmss(float(r['start_time'])+29),
                             text=item['caption'], frame_path=r['frame_path']))
        atomic_json(path, rows)
        exported += 1
    summary = dict(expected=len(manifest), original=len(sources), flagged=len(flagged),
                   repaired=len(accepted), retained=len(selected)-len(accepted),
                   unresolved=len(unresolved), unresolved_ids=unresolved,
                   exported_videos=exported, expected_videos=len(videos),
                   source_hash=source_hash, ready_for_keys=not unresolved)
    atomic_json(root / 'repair_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--repair-dir', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='Repair saved captions while source run finishes; final export stays incomplete')
    parser.add_argument('--max-clips', type=int)
    parser.add_argument('--num-shards', type=int, default=1,
                        help='Independent workers must use separate repair directories')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--checkpoint-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Molmo repair batch size per GPU; Qwen currently requires 1')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    parser.add_argument('--attn-implementation', default='sdpa', choices=['sdpa', 'flash_attention_2'])
    args = parser.parse_args()
    if args.batch_size < 1 or (args.batch_size != 1 and 'molmo2' not in args.model.lower()):
        parser.error('Positive batch size required; batching is supported only for Molmo2')
    if args.max_attempts < 1 or args.max_new_tokens < 1 or (args.max_clips is not None and args.max_clips < 1):
        parser.error('Limits must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Require num-shards > 0 and 0 <= shard-index < num-shards')
    root = args.repair_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    if root == data_dir or root == data_dir / 'captions':
        parser.error('Use a separate repair directory')
    root.mkdir(parents=True, exist_ok=True)
    # Fail fast if another repair owns these checkpoints; automatically releases on exit.
    import fcntl
    with (root / '.repair.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if ',' in os.environ.get('CUDA_VISIBLE_DEVICES', '') and args.num_shards == 1:
            if args.audit_only or args.max_clips or args.num_shards != 1 or args.shard_index != 0:
                parser.error('CUDA_VISIBLE_DEVICES cannot be combined with audit-only, max-clips, or manual sharding')
            launch_workers(args, root, data_dir)
        run(args, root, data_dir)


def merge_logs(destination, paths):
    seen = {fingerprint(row) for row in read_jsonl(destination)} if destination.exists() else set()
    for path in paths:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            signature = fingerprint(row)
            if signature not in seen:
                append_jsonl(destination, row)
                seen.add(signature)


def launch_workers(args, root, data_dir):
    devices = [d.strip() for d in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')]
    if not all(devices) or '-1' in devices or len(set(devices)) != len(devices):
        raise ValueError('CUDA_VISIBLE_DEVICES requires distinct GPU IDs')
    processes = []
    streams = []
    checkpoints = []
    try:
        for index, device in enumerate(devices):
            worker_dir = root / 'workers' / f'shard_{index:02d}-of-{len(devices):02d}'
            worker_dir.mkdir(parents=True, exist_ok=True)
            if (root/'repair_overrides.json').exists():
                atomic_json(worker_dir/'repair_overrides.json',
                            json.loads((root/'repair_overrides.json').read_text()))
            else:
                (worker_dir/'repair_overrides.json').unlink(missing_ok=True)
            checkpoint = worker_dir / 'caption_repairs.jsonl'
            merge_logs(checkpoint, [root / 'caption_repairs.jsonl'])
            checkpoints.append(checkpoint)
            command = [sys.executable, '-u', str(Path(__file__).resolve()),
                       '--data-dir', str(data_dir), '--repair-dir', str(worker_dir),
                       '--num-shards', str(len(devices)), '--shard-index', str(index),
                       '--checkpoint-only', '--model', args.model,
                       '--max-new-tokens', str(args.max_new_tokens),
                       '--max-attempts', str(args.max_attempts),
                       '--batch-size', str(args.batch_size),
                       '--attn-implementation', args.attn_implementation]
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = device
            stream = (worker_dir / 'worker.log').open('a')
            streams.append(stream)
            processes.append(subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT))
            print(f'GPU {device}: worker {index}, log={worker_dir / "worker.log"}', flush=True)
        while True:
            # Poll every child, including later workers when the first is still
            # running. A short-circuiting any() leaves later returncodes stale.
            statuses = [p.poll() for p in processes]
            failed = [code for code in statuses if code not in (None, 0, 2)]
            if failed:
                raise RuntimeError(f'Repair worker failed: {failed}; see worker logs')
            if all(code is not None for code in statuses):
                break
            time.sleep(1)
        if any(p.returncode not in (0, 2) for p in processes):
            raise RuntimeError('Repair worker failed; see worker logs')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()
        # Retain successful work even when a sibling worker fails.
        merge_logs(root / 'caption_repairs.jsonl', checkpoints)


def run(args, root, data_dir):
    manifest, sources = load_sources(data_dir)
    override_path = root/'repair_overrides.json'
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}
    for cid, config in overrides.items():
        if cid not in sources or 'molmo2' not in args.model.lower():
            raise ValueError(f'Invalid Molmo review override: {cid}')
        if set(config)-{'prompt','repetition_penalty','no_repeat_ngram_size','reason'}:
            raise ValueError(f'Unknown override fields: {cid}')
        if not isinstance(config.get('prompt'), str) or not config['prompt'].strip():
            raise ValueError(f'Override requires a nonempty prompt: {cid}')
        if not 1 <= config.get('repetition_penalty',1.05) <= 2:
            raise ValueError(f'Invalid repetition penalty: {cid}')
        ngram = config.get('no_repeat_ngram_size',0)
        if not isinstance(ngram,int) or not 0 <= ngram <= 20:
            raise ValueError(f'Invalid ngram constraint: {cid}')
    flagged = {cid: quality_issues(row.get('caption')) for cid, row in sources.items()}
    flagged = {cid: issues for cid, issues in flagged.items() if issues}
    for cid in overrides:
        flagged.setdefault(cid, []).append('manual_visual_review')
    missing = sorted(set(manifest)-set(sources))
    hashes = {cid: fingerprint(sources.get(cid)) for cid in manifest}
    source_hash = fingerprint(hashes)
    atomic_json(root / 'caption_audit.json', dict(expected=len(manifest), existing=len(sources),
                missing=missing, flagged=flagged, source_hash=source_hash,
                issue_counts=dict(collections.Counter(i for v in flagged.values() for i in v))))
    print(f'Audit: {len(sources)}/{len(manifest)} captions; {len(flagged)} flagged; {len(missing)} missing.', flush=True)
    if args.audit_only:
        return
    if missing and not args.allow_incomplete:
        raise RuntimeError('Original captioning is incomplete. Rerun after it finishes; audit saved.')
    is_molmo = 'molmo2' in args.model.lower()
    repair_prompt = MOLMO_PROMPT if is_molmo else PROMPT
    settings = dict(pipeline='caption-repair-v1', model=args.model, prompt=repair_prompt,
                    max_new_tokens=args.max_new_tokens, image_max_size=512, seed=3407,
                    repetition_penalty=1.05, retry_sampling=dict(temperature=0.7, top_p=0.8, top_k=20))
    if is_molmo:
        settings.update(pipeline='molmo2-caption-repair-v1', batch_size=args.batch_size,
                        frame_sampling='all_saved_frames', seed_scheme='batch_ids_and_attempt',
                        repetition_penalty_scope='generated_text_only')
    signature = fingerprint(settings)
    atomic_json(root / 'repair_config.json', settings)
    override_settings = {cid:{**settings, **config} for cid,config in overrides.items()}
    signatures = {cid:fingerprint(config) for cid,config in override_settings.items()}
    atomic_json(root/'repair_override_configs.json',
                {cid:dict(signature=signatures[cid], settings=config) for cid,config in override_settings.items()})
    attempts = collections.Counter()
    accepted = {}
    log = root / 'caption_repairs.jsonl'
    if log.exists():
        for row in read_jsonl(log):
            cid = row['clip_id']
            if row.get('repair_config') != signatures.get(cid,signature) or row.get('original_hash') != hashes.get(cid):
                continue
            attempts[cid] = max(attempts[cid], row['attempt'])
            if row['status'] == 'accepted' and not quality_issues(row['caption']) and row['finish_reason'] == 'eos':
                accepted[cid] = row
    pending = [cid for cid in sorted(flagged) if cid not in accepted and attempts[cid] < args.max_attempts]
    pending = [cid for cid in pending
               if int(fingerprint(cid)[:16], 16) % args.num_shards == args.shard_index]
    if args.max_clips:
        pending = pending[:args.max_clips]
    if not args.checkpoint_only and pending:
        publish(root, manifest, sources, accepted, flagged, source_hash)
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Caption repair requires an available CUDA GPU')
        if is_molmo:
            try:
                from .caption_clips import load_model
            except ImportError:
                from caption_clips import load_model
            model, processor = load_model(args.model, args.attn_implementation)
        else:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, device_map={'': 0},
                       dtype='auto', attn_implementation=args.attn_implementation)
            model.eval()
            processor = AutoProcessor.from_pretrained(args.model)
        processor.tokenizer.padding_side = 'left'
        index = 0
        for batch in repair_batches(pending, args.batch_size, overrides):
            batch_settings = override_settings.get(batch[0], settings)
            for attempt in range(1, args.max_attempts+1):
                active = [cid for cid in batch if cid not in accepted and attempts[cid] < attempt]
                if not active:
                    continue
                seed_key = active if is_molmo else active[0]
                seed = 3407 + int(fingerprint(seed_key)[:8], 16) + attempt
                torch.manual_seed(seed)
                prompt = batch_settings['prompt'] + ('\nKeep this attempt under 120 words. Finish the paragraph and stop.' if attempt > 1 else '')
                # GPU/decoder errors abort instead of consuming quality retries or marking success.
                began = time.monotonic()
                if is_molmo:
                    outputs = generate_molmo_batch(model, processor, [manifest[c] for c in active],
                                                   prompt, args.max_new_tokens, retry=attempt > 1,
                                                   penalty=batch_settings['repetition_penalty'],
                                                   no_repeat_ngram_size=batch_settings.get('no_repeat_ngram_size',0))
                else:
                    outputs = [generate_one(model, processor, manifest[active[0]], prompt,
                                             args.max_new_tokens, retry=attempt > 1)]
                for cid, (caption, tokens, finish) in zip(active, outputs):
                    issues = quality_issues(caption)
                    if finish != 'eos':
                        issues.append('no_eos')
                    row = dict(**manifest[cid])
                    row.update(caption=caption, model=args.model, repair_config=signatures.get(cid,signature),
                               original_hash=hashes[cid], original_issues=flagged[cid], attempt=attempt,
                               prompt=prompt, generated_tokens=tokens, finish_reason=finish,
                               quality_issues=issues, status='needs_review' if issues else 'accepted',
                               generation_seed=seed, saved_at=time.time())
                    append_jsonl(log, row)
                    attempts[cid] = attempt
                    print(f'{min(index+len(batch),len(pending))}/{len(pending)} {cid} attempt={attempt} tokens={tokens} issues={issues}', flush=True)
                    if not issues:
                        accepted[cid] = row
                print(f'Repair batch={len(active)} took {time.monotonic()-began:.1f}s', flush=True)
            index += len(batch)
    if args.checkpoint_only:
        unresolved = [cid for cid in flagged if cid not in accepted
                      and int(fingerprint(cid)[:16],16) % args.num_shards == args.shard_index]
        atomic_json(root / 'worker_summary.json', dict(unresolved=unresolved, accepted=len(accepted)))
        if unresolved:
            raise SystemExit(2)
        return
    summary = publish(root, manifest, sources, accepted, flagged, source_hash)
    print(json.dumps({k:v for k,v in summary.items() if k != 'unresolved_ids'}, indent=2), flush=True)
    if summary['unresolved']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
