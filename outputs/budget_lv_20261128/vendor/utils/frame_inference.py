"""Qwen3-VL inference over captions and saved MERIT JPEG images."""
import json
from pathlib import Path
import time
import re
import math

from .data import question_options
from .prompting import build_prompt, simple_question_header, simple_evidence_header, uses_candidate_layout
from .metrics import parse_output
from .devices import validate_cuda


def build_frame_prompt(row, args):
    """Render simple candidate evidence or MERIT round history with JPEG blocks."""
    evidence = row['evidence']
    positions = []
    for item in evidence:
        position = (item.get('round'), item.get('round_rank'))
        if any(type(v) is not int or v < 1 for v in position):
            raise ValueError(f"{row['uid']}: MERIT evidence requires positive round/rank")
        if not isinstance(item.get('filtered_info'), str) or not isinstance(item.get('frame_paths'), list):
            raise ValueError(f"{row['uid']}: MERIT evidence requires filtered_info and frame_paths")
        if item.get('video_id') != row['video_id']:
            raise ValueError(f"{row['uid']}: MERIT evidence video mismatch")
        positions.append(position)
    if len(set(positions)) != len(positions):
        raise ValueError(f"{row['uid']}: duplicate MERIT round/rank")
    evidence = sorted(evidence, key=lambda e: (e['round'], e['round_rank']))
    ordered_row = {**row, 'evidence': evidence}
    messages, order = build_prompt(ordered_row, 'retrieval', args.seed, args.mode)
    choices, embedded = question_options(row)
    query = 'Query: ' + row['question']
    if not embedded:
        query += '\nChoices: ' + ' '.join(f'({k}) {choices[k]}' for k in sorted(choices))
    simple = uses_candidate_layout(row)
    content = [{'type': 'text', 'text': simple_question_header(row) if simple else query + '\n\nContext:\n'}]
    last_round = None
    for i, item in enumerate(evidence, 1):
        if not simple and item['round'] != last_round:
            last_round = item['round']
            content.append({'type': 'text', 'text': f'## Round {last_round} Results:\n'})
        header = simple_evidence_header(i, item) if simple else f"[E{i} | {item['timestamp']}]\n{item['caption']}\n"
        content.append({'type': 'text', 'text': header})
        if not simple and item['filtered_info']:
            content.append({'type': 'text', 'text': '\n[Relevant Info]\n' + item['filtered_info'] + '\n'})
        paths = item['frame_paths']
        for path in paths:
            if not isinstance(path, str) or Path(path).suffix.lower() not in ('.jpg', '.jpeg') or not Path(path).is_file():
                raise ValueError(f"{row['uid']}: missing MERIT frame: {path}")
        if getattr(args, 'frame_layout', 'images') == 'video':
            timestamps = saved_frame_timestamps(item)
            content.append({'type': 'video', 'video': [str(Path(p).resolve()) for p in paths],
                            'min_pixels': 4096, 'max_pixels': args.image_max_pixels,
                            'frame_timestamps': timestamps})
        else:
            for path in paths:
                content.append({'type': 'image', 'image': str(Path(path).resolve()),
                                'min_pixels': 4096, 'max_pixels': args.image_max_pixels})
    return [messages[0], {'role': 'user', 'content': content}], order


def vision_processor_inputs(images, videos):
    if videos:
        raise ValueError('MP4/video inputs are no longer supported; export JPEG evidence')
    return {'images': images}


def saved_frame_timestamps(item):
    """Absolute seconds from explicit metadata or the exporter's HHMMSS filenames."""
    paths = item['frame_paths']
    times = item.get('frame_timestamps')
    if times is None:
        times = []
        for path in paths:
            match = re.search(r'_(\d{2,})(\d{2})(\d{2})$', Path(path).stem)
            if not match:
                raise ValueError(f'cannot determine JPEG timestamp: {path}; supply frame_timestamps')
            h, m, s = map(int, match.groups())
            if m >= 60 or s >= 60:
                raise ValueError(f'invalid HHMMSS JPEG timestamp: {path}')
            times.append(h * 3600 + m * 60 + s)
    times = [float(t) for t in times]
    if len(times) != len(paths) or not times:
        raise ValueError('video layout requires saved JPEGs with matching timestamps')
    if any(not math.isfinite(t) or t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('video frame timestamps must be finite, nonnegative and strictly increasing')
    return times


def prepare_vision_inputs(messages):
    """Preserve sampled JPEGs and their true times; never decode/resample MP4s."""
    from qwen_vl_utils import process_vision_info
    blocks = [part for conversation in messages for message in conversation
              if isinstance(message['content'], list) for part in message['content']
              if part.get('type') == 'video']
    if not blocks:
        images, videos = process_vision_info(messages, image_patch_size=16)
        return vision_processor_inputs(images, videos)
    # Load/resize exactly like independent images. fetch_video would perform an
    # additional resize and can change the spatial grid, confounding comparisons.
    import numpy as np
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    images = []
    for conversation in messages:
        for message in conversation:
            if isinstance(message['content'], list):
                images.extend(fetch_image(part, image_patch_size=16) for part in message['content']
                              if part.get('type') == 'image')
    tensors, metadata = [], []
    for block in blocks:
        frames = [fetch_image(dict(image=path, min_pixels=block['min_pixels'],
                                  max_pixels=block['max_pixels']), image_patch_size=16)
                  for path in block['video']]
        if len({frame.size for frame in frames}) != 1:
            raise ValueError('all saved frames within a clip must have matching resized dimensions')
        tensor = torch.stack([torch.from_numpy(np.array(frame).transpose(2, 0, 1)) for frame in frames])
        times = list(block['frame_timestamps'])
        if tensor.shape[0] != len(times):
            raise ValueError('video loader changed the saved frame count')
        if len(times) % 2:
            tensor = torch.cat([tensor, tensor[-1:]], dim=0)
            times.append(times[-1])
        tensors.append(tensor)
        # Millisecond timebase supports irregularly spaced, absolute timestamps.
        metadata.append(dict(fps=1000.0, frames_indices=[round(t * 1000) for t in times],
                             total_num_frames=round(times[-1] * 1000) + 1))
    return dict(images=images or None, videos=tensors, video_metadata=metadata, do_sample_frames=False)


def load_frame_solver(args):
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForImageTextToText

    validate_cuda(torch)
    torch.manual_seed(args.seed)
    adapter = getattr(args, 'adapter', None)
    if adapter:
        from peft import PeftConfig, PeftModel
        adapter_config = PeftConfig.from_pretrained(adapter)
        base = adapter_config.base_model_name_or_path
        if base != args.model and Path(base).resolve() != Path(args.model).resolve():
            raise ValueError(f'adapter was trained from {base}; pass that checkpoint with --model')
    processor = AutoProcessor.from_pretrained(adapter or args.model)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype='auto', device_map='auto', attn_implementation='sdpa')
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    args.runtime = {'torch': torch.__version__, 'transformers': transformers.__version__,
                    'input_format': 'merit-jpeg-' + getattr(args, 'frame_layout', 'images'),
                    'device_map': {k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                    'model_commit': getattr(model.config, '_commit_hash', None)}
    context_limit = getattr(model.config.text_config, 'max_position_embeddings',
                            args.max_input_tokens + args.max_new_tokens)
    def predict(examples):
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start:start + args.batch_size]
            prepared = [build_frame_prompt(row, args) for row in batch]
            messages = [m for m, _ in prepared]
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False) for m in messages]
            label = f'[VL {start + 1}-{start + len(batch)}/{len(examples)}]'
            clip_count = sum(len(order) for _, order in prepared)
            print(f'{label} Loading JPEGs for {clip_count} clips; uid={batch[0]["uid"]}', flush=True)
            decode_started = time.perf_counter()
            vision_inputs = prepare_vision_inputs(messages)
            print(f'{label} Loaded JPEGs in {time.perf_counter() - decode_started:.1f}s; processing inputs', flush=True)
            encoded = processor(text=texts, **vision_inputs,
                                do_resize=False, padding=True,
                                truncation=False, return_tensors='pt')
            lengths = encoded['attention_mask'].sum(dim=1).tolist()
            if max(lengths) > args.max_input_tokens or max(lengths) + args.max_new_tokens > context_limit:
                raise ValueError(f'input/context token limit exceeded at {batch[0]["uid"]}; reduce exported image count/pixels or increase --max-input-tokens')
            print(f'{label} Input tokens: {lengths}; generating', flush=True)
            encoded = encoded.to(model.get_input_embeddings().weight.device)

            def synchronize():
                for device in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(device)

            constraints = {}
            if getattr(args, 'constrained_decoding', False):
                from .constrained_decoding import generation_constraints
                constraints = generation_constraints(
                    tokenizer, [row['options'] for row in batch],
                    [len(order) for _, order in prepared], args.mode,
                    encoded['input_ids'].shape[1], args.max_new_tokens)
            synchronize()
            began = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, do_sample=False, num_beams=1,
                                        temperature=None, top_p=None, top_k=None,
                                        max_new_tokens=args.max_new_tokens,
                                        pad_token_id=tokenizer.pad_token_id, **constraints)
            synchronize()
            elapsed = time.perf_counter() - began
            print(f'{label} Generation finished in {elapsed:.1f}s', flush=True)
            tokens = output[:, encoded['input_ids'].shape[1]:]
            raw_outputs = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            for i, (row, raw) in enumerate(zip(batch, raw_outputs)):
                parsed = parse_output(raw, row['options'], prepared[i][1], args.mode)
                yield {**parsed, 'mode': args.mode, 'gold_evidence_ids': row.get('gold_evidence_ids'),
                       'uid': row['uid'], 'video_id': row['video_id'], 'raw_output': raw,
                       'gold_answer': row.get('answer'),
                       'correct': parsed['prediction'] == row['answer'] if row.get('answer') is not None else None,
                       'question_type': row.get('question_type', []), 'evidence_order': prepared[i][1],
                       'input_tokens': int(lengths[i]),
                       'output_tokens': int((tokens[i] != tokenizer.pad_token_id).sum().item()),
                       'generation_seconds': elapsed / len(batch)}

    return predict


def generate(examples, args):
    yield from load_frame_solver(args)(examples)
