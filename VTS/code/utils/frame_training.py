"""Lazy JPEG collation and language-only LoRA for Qwen3-VL."""
from types import SimpleNamespace

from .supervision import supervision_fields
from .frame_inference import build_frame_prompt, prepare_vision_inputs


def prepare_frame_records(args, train, validation):
    prompt_args = SimpleNamespace(**{**vars(args), 'mode': 'raft' if args.mode in ('raft', 'evidence-answer') else 'answer-only'})
    prepared = []
    for split in (train, validation):
        records = []
        for row in split:
            messages, order = build_frame_prompt(row, prompt_args)
            records.append(dict(uid=row['uid'], messages=messages,
                                evidence_order=order, **supervision_fields(row, args.mode, order)))
        prepared.append(records)
    return prepared


class FrameAnswerCollator:
    def __init__(self, processor, max_length):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, features):
        import torch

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
        encoded = processor(text=prefixes, **prepare_vision_inputs(messages),
                            do_resize=False, padding=True,
                            truncation=False, return_tensors='pt')
        lengths = encoded['attention_mask'].sum(dim=1).tolist()
        sizes = [length + len(target) for length, target in zip(lengths, targets)]
        for row, size in zip(features, sizes):
            if size > self.max_length:
                raise ValueError(f"{row['uid']}: training example has {size} tokens, exceeds limit {self.max_length}; reduce exported image count/pixels")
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
        # Evidence labels remain record metadata; supervision is entirely in
        # the assistant target (evidence IDs + answer), not an auxiliary head.
        encoded.update(input_ids=ids, attention_mask=mask, labels=labels)
        return encoded


def load_training_backend(args):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = 'right'
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype={'bf16': torch.bfloat16, 'fp16': torch.float16,
                           'fp32': torch.float32}[args.precision], attn_implementation='sdpa')
    # Explicit language module paths avoid adapting the vision encoder or merger.
    targets = [name for name, module in model.named_modules()
               if name.startswith('model.language_model.') and isinstance(module, torch.nn.Linear)]
    if not targets:
        raise ValueError('no Qwen3-VL language linear layers found for LoRA')
    limit = min(args.max_length, model.config.text_config.max_position_embeddings)
    return model, processor, FrameAnswerCollator(processor, limit), targets
