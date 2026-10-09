"""Qwen3-VL video backend, with the same ordering and scoring as text inference."""
import json
from pathlib import Path
import time

from .data import question_options
from .prompting import build_prompt
from .metrics import parse_output
from .video_sampling import sampled_video_reader


def load_pool(filename):
    filename = Path(filename)
    pool = {}
    with filename.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            clip_id = item['clip_id']
            if clip_id in pool:
                raise ValueError(f'duplicate clip_id in evidence pool: {clip_id}')
            path = Path(item['clip_path'])
            pool[clip_id] = {**item, 'clip_path': str((filename.parent / path).resolve())}
    return pool


def build_video_prompt(row, pool, args):
    # Share the seeded ordering and output protocol with the text baseline.
    messages, order = build_prompt(row, args.evidence_order, args.seed, args.mode)
    choices, embedded = question_options(row)
    question = 'Question:\n' + row['question']
    if not embedded:
        question += '\n\nOptions:\n' + '\n'.join(f'{k}. {choices[k]}' for k in sorted(choices))
    content = [{'type': 'text', 'text': question + '\n\nEvidence:'}]
    evidence = {item['clip_id']: item for item in row['evidence']}
    for i, clip_id in enumerate(order, 1):
        if clip_id not in pool:
            raise ValueError(f"uid={row['uid']}: clip_id missing from evidence pool: {clip_id}")
        clip = pool[clip_id]
        if clip['video_id'] != row['video_id']:
            raise ValueError(f'video_id mismatch for {clip_id}')
        if not Path(clip['clip_path']).is_file():
            raise FileNotFoundError(f"{clip_id}: {clip['clip_path']}")
        content.append({'type': 'text', 'text': f"\n[E{i} | {evidence[clip_id]['timestamp']}]"})
        content.append({'type': 'video', 'video': clip['clip_path'],
                        'fps': args.video_fps, 'min_frames': 4,
                        'max_frames': args.video_max_frames,
                        'min_pixels': 4096, 'max_pixels': args.video_max_pixels})
        if args.include_captions:
            content.append({'type': 'text', 'text': evidence[clip_id]['caption']})
    return [messages[0], {'role': 'user', 'content': content}], order


def generate(examples, args):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    if args.gpus is not None:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(args.gpus.split(',')):
            raise ValueError('requested GPUs are not all visible; check --gpus and CUDA availability')
    torch.manual_seed(args.seed)
    pool = load_pool(args.evidence_pool)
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
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype='auto', device_map='auto', attn_implementation='sdpa')
    if adapter:
        if 'evidence_head' in (adapter_config.modules_to_save or []):
            from .evidence_training import attach_evidence_head
            attach_evidence_head(model)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    args.runtime = {'torch': torch.__version__, 'transformers': transformers.__version__,
                    'video_reader': 'pyav_sampled', 'video_decode_threads': 1, 'video_rgb_threads': 1,
                    'device_map': {k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                    'model_commit': getattr(model.config, '_commit_hash', None)}
    context_limit = getattr(model.config.text_config, 'max_position_embeddings',
                            args.max_input_tokens + args.max_new_tokens)
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start:start + args.batch_size]
        prepared = [build_video_prompt(row, pool, args) for row in batch]
        messages = [m for m, _ in prepared]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False) for m in messages]
        label = f'[VL {start + 1}-{start + len(batch)}/{len(examples)}]'
        clip_count = sum(len(order) for _, order in prepared)
        print(f'{label} Decoding {clip_count} clips; uid={batch[0]["uid"]}', flush=True)
        decode_started = time.perf_counter()
        with sampled_video_reader():
            images, videos, kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        print(f'{label} Decoded videos in {time.perf_counter() - decode_started:.1f}s; processing inputs', flush=True)
        tensors, metadata = map(list, zip(*videos))
        encoded = processor(text=texts, images=images, videos=tensors,
                            video_metadata=metadata, do_resize=False, padding=True,
                            truncation=False, return_tensors='pt', **kwargs)
        lengths = encoded['attention_mask'].sum(dim=1).tolist()
        if max(lengths) > args.max_input_tokens or max(lengths) + args.max_new_tokens > context_limit:
            raise ValueError(f'input/context token limit exceeded at {batch[0]["uid"]}; reduce video frames/pixels or increase --max-input-tokens')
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
