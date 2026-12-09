"""MERIT image captioning with local Qwen replicas and durable checkpoints."""
import hashlib
import gc
import json
import os
from pathlib import Path
import sys
import time


def hhmmss(seconds):
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}{minutes:02d}{seconds:02d}'


def frame_files(record):
    folder = Path(record['frame_path'])
    files = sorted(p for p in folder.glob('*.jpg') if not p.name.endswith('.tmp.jpg'))
    if not files:
        raise ValueError(f'No JPEG frames in {folder}')
    if 'frame_count' in record and len(files) != record['frame_count']:
        raise ValueError(f'Frame count mismatch in {folder}')
    return files


def load_records(args):
    root = Path(args.data_dir).expanduser().resolve()
    if args.frame_dir:
        frames = Path(args.frame_dir).expanduser().resolve()
        if not frames.is_dir():
            raise FileNotFoundError(frames)
        records = []
        for video in sorted(p for p in frames.iterdir() if p.is_dir()):
            for index, folder in enumerate(sorted(p for p in video.iterdir() if p.is_dir())):
                suffix = folder.name.removeprefix(video.name + '_')
                if len(suffix) != 6 or not suffix.isdigit():
                    raise ValueError(f'Invalid MERIT clip folder: {folder}')
                start = int(suffix[:2])*3600 + int(suffix[2:4])*60 + int(suffix[4:])
                records.append(dict(clip_id=f'{video.name}_clip_{index:05d}',
                    video_id=video.name, clip_index=index, start_time=start,
                    end_time=start+30, frame_path=str(folder), media_type='frames'))
    else:
        manifest = Path(args.manifest).expanduser().resolve() if args.manifest else root/'evidence_pool.jsonl'
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    seen = set()
    for record in records:
        for key in ('clip_id', 'video_id', 'start_time', 'frame_path'):
            if key not in record:
                raise ValueError(f'Frame captioning requires {key}: {record}')
        video_id = str(record['video_id'])
        if video_id in ('.', '..') or '/' in video_id or '\\' in video_id:
            raise ValueError(f'Invalid video ID: {video_id}')
        if record['clip_id'] in seen:
            raise ValueError(f'Duplicate clip ID: {record["clip_id"]}')
        seen.add(record['clip_id'])
        frame_files(record)
    if not records:
        raise ValueError('No frame records found')
    return records


def sampled_frame_files(record, limit=None):
    files = frame_files(record)
    if limit is None or limit >= len(files):
        return files
    if limit == 1:
        return [files[len(files)//2]]
    return [files[int(i*(len(files)-1)/(limit-1))] for i in range(limit)]


def caption_batch(model, processor, records, prompt, max_tokens, frame_limit=None):
    """Match MERIT's Qwen image path: thumbnails, vision utility, processor."""
    import torch
    from PIL import Image
    if getattr(model.config, 'model_type', '') == 'molmo2':
        # Use Molmo's own multi-image processor, not Qwen's visual token layout.
        conversations = []
        for record in records:
            content = []
            for path in sampled_frame_files(record, frame_limit):
                with Image.open(path) as source:
                    image = source.convert('RGB')
                    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                content.append(dict(type='image', image=image))
            content.append(dict(type='text', text=prompt))
            conversations.append([dict(role='user', content=content)])
        processor.tokenizer.padding_side = 'left'
        inputs = processor.apply_chat_template(
            conversations, tokenize=True, padding=True,
            add_generation_prompt=True, return_tensors='pt', return_dict=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        print(f'Caption batch={len(records)}, input tokens={inputs["attention_mask"].sum(dim=1).tolist()}', flush=True)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return [text.strip() for text in processor.tokenizer.batch_decode(
            generated[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)]
    from qwen_vl_utils import process_vision_info
    conversations = []
    for record in records:
        content = []
        for path in sampled_frame_files(record, frame_limit):
            with Image.open(path) as source:
                image = source.convert('RGB')
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            content.append({'type': 'image', 'image': image})
        content.append({'type': 'text', 'text': prompt})
        conversations.append([{'role': 'user', 'content': content}])
    texts = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
             for c in conversations]
    images, videos = process_vision_info(conversations, image_patch_size=16)[:2]
    inputs = processor(text=texts, images=images, videos=videos,
                       padding=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    trimmed = [result[len(source):] for source, result in zip(inputs.input_ids, generated)]
    return [t.strip() for t in processor.batch_decode(trimmed, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)]


def try_caption_batch(model, processor, batch, prompt, max_tokens, frame_limit):
    import torch
    try:
        return caption_batch(model, processor, batch, prompt, max_tokens, frame_limit)
    except torch.cuda.OutOfMemoryError:
        # Leave the exception scope before clearing tensors held by its traceback.
        return None


def read_completed(path, signature):
    completed = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('caption_config') == signature and row.get('status') == 'complete':
                completed[row['clip_id']] = row
    return completed


def export_video(records, completed, output_dir):
    """Only publish complete per-video JSON, compatible with MERIT extract_keys."""
    if any(r['clip_id'] not in completed for r in records):
        return
    rows = []
    for record in sorted(records, key=lambda r: float(r['start_time'])):
        row = completed[record['clip_id']]
        rows.append(dict(start_time=hhmmss(row['start_time']),
                         end_time=hhmmss(float(row['start_time'])+29),
                         text=row['caption'], frame_path=row['frame_path']))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'{records[0]["video_id"]}.json'
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def run(args, runtime):
    if args.frame_dir and args.manifest:
        raise ValueError('Choose --frame-dir or --manifest, not both')
    prompt = args.prompt if args.prompt is not None else Path(args.prompt_file or
        Path(__file__).resolve().parents[1]/'prompts/merit_caption.txt').read_text()
    if args.prompt is not None and args.prompt_file:
        raise ValueError('Choose --prompt or --prompt-file, not both')
    max_tokens = args.max_new_tokens if args.max_new_tokens is not None else 2048
    config = dict(pipeline='merit-images-v1', model=args.model, prompt=prompt,
                  max_new_tokens=max_tokens, image_max_size=512)
    frame_limit = getattr(args, 'caption_frames', None)
    crop_limit = getattr(args, 'molmo_max_crops', None)
    if frame_limit is not None:
        config['caption_frames'] = frame_limit
    if crop_limit is not None:
        config['molmo_max_crops'] = crop_limit
    if 'molmo2' in args.model.lower() and args.batch_size > 1:
        config['batch_size'] = args.batch_size
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'captions'
    devices = [d.strip() for d in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')]
    if len(devices) > 1:
        if not all(devices) or '-1' in devices or len(set(devices)) != len(devices):
            raise ValueError('Invalid CUDA_VISIBLE_DEVICES')
        if args.num_shards != 1 or args.shard_index != 0 or args.output:
            raise ValueError('Multiple visible GPUs manage shards automatically; omit shard flags and --output')
        runtime.launch_gpu_workers(devices, sys.argv[1:])
        if not args.dry_run:
            completed = {}
            for index in range(len(devices)):
                completed.update(read_completed(root/f'merit_captions.shard_{index:02d}-of-{len(devices):02d}.jsonl', signature))
            path = root/'merit_captions.jsonl'
            temp = path.with_suffix('.jsonl.tmp')
            temp.write_text(''.join(json.dumps(completed[k], ensure_ascii=False)+'\n' for k in sorted(completed)))
            temp.replace(path)
        return
    records = load_records(args)
    # Shard whole videos so workers never race over the same per-video JSON.
    records = [r for r in records if runtime.belongs_to_shard(str(r['video_id']), args.shard_index, args.num_shards)]
    output = Path(args.output).expanduser().resolve() if args.output else root/(
        'merit_captions.jsonl' if args.num_shards == 1 else
        f'merit_captions.shard_{args.shard_index:02d}-of-{args.num_shards:02d}.jsonl')
    completed = read_completed(output, signature)
    pending = [r for r in records if r['clip_id'] not in completed]
    if args.max_clips is not None:
        pending = pending[:args.max_clips]
    print(f'MERIT frames: shard {args.shard_index}/{args.num_shards}, '
          f'{len(records)} assigned, {len(pending)} pending; output={output}', flush=True)
    if args.dry_run:
        return
    by_video = {}
    for record in records:
        by_video.setdefault(record['video_id'], []).append(record)
    for video_records in by_video.values():
        export_video(video_records, completed, output_dir)
    if not pending:
        return
    model, processor = runtime.load_model(args.model, args.attn_implementation)
    if crop_limit is not None:
        processor.image_processor.max_crops = crop_limit
    start = 0
    effective_batch_size = args.batch_size
    while start < len(pending):
        batch = pending[start:start+effective_batch_size]
        began = time.monotonic()
        captions = try_caption_batch(model, processor, batch, prompt, max_tokens, frame_limit)
        if captions is None:
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise RuntimeError('Captioning one clip exceeds GPU memory; saved captions are preserved')
            effective_batch_size = max(1, len(batch)//2)
            print(f'Caption CUDA OOM: retrying unsaved clips with batch={effective_batch_size}; '
                  'keeping this smaller batch for this worker', flush=True)
            continue
        elapsed = time.monotonic()-began
        print(f'Caption batch took {elapsed:.1f}s ({elapsed/len(batch):.2f}s/clip)', flush=True)
        enriched = [dict(r, caption_config=signature, caption_settings=config) for r in batch]
        runtime.append_results(output, enriched, captions, args.model, 1.0, prompt)
        for record, caption in zip(enriched, captions):
            completed[record['clip_id']] = dict(record, caption=caption)
        for video in {r['video_id'] for r in batch}:
            export_video(by_video[video], completed, output_dir)
        print(f'MERIT frames: {min(start+len(batch), len(pending))}/{len(pending)} captions saved', flush=True)
        start += len(batch)
