"""Lazy video collation and language-only LoRA for Qwen3-VL."""
from types import SimpleNamespace

from .supervision import supervision_fields
from .video_inference import build_video_prompt, load_pool
from .video_sampling import sampled_video_reader


def prepare_video_records(args, train, validation):
    pool = load_pool(args.evidence_pool)
    prompt_args = SimpleNamespace(**{**vars(args), 'mode': 'raft' if args.mode in ('raft', 'evidence-answer') else 'answer-only'})
    prepared = []
    for split in (train, validation):
        records = []
        for row in split:
            messages, order = build_video_prompt(row, pool, prompt_args)
            records.append(dict(uid=row['uid'], messages=messages,
                                evidence_order=order, **supervision_fields(row, args.mode, order)))
        prepared.append(records)
    return prepared


class VideoAnswerCollator:
    def __init__(self, processor, max_length, cache_dir=None):
        self.processor = processor
        self.max_length = max_length
        self.cache_dir = cache_dir

    def __call__(self, features):
        import torch
        from qwen_vl_utils import process_vision_info

        processor = self.processor
        tokenizer = processor.tokenizer
        messages = [row['messages'] for row in features]
        prefixes = [processor.apply_chat_template(m, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False) for m in messages]
        targets = []
        for row, prefix in zip(features, prefixes):
            completed = processor.apply_chat_template(
                row['messages'] + [{'role': 'assistant', 'content': row['target']}],
                tokenize=False, add_generation_prompt=False, enable_thinking=False)
            if not completed.startswith(prefix):
                raise ValueError(f"{row['uid']}: chat template cannot align training and inference prefixes")
            # Check the token boundary before adding the native assistant ending.
            prompt_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
            full_ids = tokenizer(completed, add_special_tokens=False)['input_ids']
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(f"{row['uid']}: tokenization boundary changed at assistant answer")
            target = full_ids[len(prompt_ids):]
            if tokenizer.eos_token_id not in target or target.index(tokenizer.eos_token_id) == 0:
                raise ValueError(f"{row['uid']}: target must contain answer and end-of-turn tokens")
            targets.append(target[:target.index(tokenizer.eos_token_id) + 1])
        with sampled_video_reader(self.cache_dir):
            images, videos, kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        tensors, metadata = map(list, zip(*videos))
        encoded = processor(text=prefixes, images=images, videos=tensors,
                            video_metadata=metadata, do_resize=False, padding=True,
                            truncation=False, return_tensors='pt', **kwargs)
        lengths = encoded['attention_mask'].sum(dim=1).tolist()
        sizes = [length + len(target) for length, target in zip(lengths, targets)]
        for row, size in zip(features, sizes):
            if size > self.max_length:
                raise ValueError(f"{row['uid']}: training example has {size} tokens, exceeds limit {self.max_length}; reduce video frames/pixels")
        width = max(sizes)
        ids = torch.full((len(features), width), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, (length, target, size) in enumerate(zip(lengths, targets, sizes)):
            ids[i, :length] = encoded['input_ids'][i, :length]
            ids[i, length:size] = torch.tensor(target)
            labels[i, length:size] = torch.tensor(target)
            mask[i, :size] = 1
        # Keep visual tensors and grid metadata in processor order across the batch.
        if 'evidence_labels' in features[0]:
            from .evidence_training import evidence_features, collate_evidence
            auxiliary = [evidence_features(tokenizer, ids[i, :length].tolist(), row['evidence_labels'])
                         for i, (row, length) in enumerate(zip(features, lengths))]
            encoded.update(collate_evidence(auxiliary))
        encoded.update(input_ids=ids, attention_mask=mask, labels=labels)
        return encoded


def load_training_backend(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = 'right'
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype={'bf16': torch.bfloat16, 'fp16': torch.float16,
                           'fp32': torch.float32}[args.precision], attn_implementation='sdpa')
    # Explicit language module paths avoid adapting the vision encoder or merger.
    targets = [name for name, module in model.named_modules()
               if name.startswith('model.language_model.') and isinstance(module, torch.nn.Linear)]
    if not targets:
        raise ValueError('no Qwen3-VL language linear layers found for LoRA')
    limit = min(args.max_length, model.config.text_config.max_position_embeddings)
    return model, processor, VideoAnswerCollator(processor, limit, getattr(args, 'video_cache_dir', None)), targets
