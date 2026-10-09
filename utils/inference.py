"""Lazy-loaded Transformers backend. GPU visibility must be set before importing torch."""
import time
from .prompting import build_prompt
from .metrics import parse_output
from .modeling import load_tokenizer, load_text_model


def generate(examples, args):
    import torch
    import transformers

    if args.gpus is not None:
        requested = len(args.gpus.split(','))
        if not torch.cuda.is_available() or torch.cuda.device_count() != requested:
            raise ValueError('requested GPUs are not all visible; check --gpus and CUDA availability')
    torch.manual_seed(args.seed)
    if args.adapter:
        from peft import PeftConfig
        adapter_config = PeftConfig.from_pretrained(args.adapter)
        from pathlib import Path
        base = adapter_config.base_model_name_or_path
        if base != args.model and Path(base).resolve() != Path(args.model).resolve():
            raise ValueError(f'adapter was trained from {base}; pass that checkpoint with --model')
    tokenizer = load_tokenizer(args.adapter or args.model)
    if not tokenizer.chat_template:
        raise ValueError('the solver must provide a chat template')
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_text_model(
        args.model, torch_dtype='auto', device_map='auto',
    )
    if args.adapter:
        from peft import PeftModel
        if 'evidence_head' in (adapter_config.modules_to_save or []):
            from .evidence_training import attach_evidence_head
            attach_evidence_head(model)
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    args.runtime = {'torch': torch.__version__, 'transformers': transformers.__version__,
                    'device_map': {k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                    'model_commit': getattr(model.config, '_commit_hash', None)}
    context_limit = getattr(model.config, 'max_position_embeddings', args.max_input_tokens + args.max_new_tokens)
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start:start + args.batch_size]
        prepared = [build_prompt(r, args.evidence_order, args.seed, args.mode) for r in batch]
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) for m, _ in prepared]
        encoded = tokenizer(prompts, padding=True, truncation=False, add_special_tokens=False, return_token_type_ids=False, return_tensors='pt')
        lengths = encoded['attention_mask'].sum(dim=1).tolist()
        if max(lengths) > args.max_input_tokens or max(lengths) + args.max_new_tokens > context_limit:
            raise ValueError(f'input/context token limit exceeded in batch beginning with {batch[0]["uid"]}; shorten evidence or adjust limits')
        encoded = {k: v.to(model.get_input_embeddings().weight.device) for k, v in encoded.items()}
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
        tokens = output[:, encoded['input_ids'].shape[1]:]
        texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        for i, (row, raw) in enumerate(zip(batch, texts)):
            parsed = parse_output(raw, row['options'], prepared[i][1], args.mode)
            prediction = parsed['prediction']
            yield {**parsed, 'mode': args.mode, 'gold_evidence_ids': row.get('gold_evidence_ids'), 'uid': row['uid'], 'video_id': row['video_id'], 'raw_output': raw,
                   'prediction': prediction, 'gold_answer': row.get('answer'),
                   'correct': prediction == row['answer'] if row.get('answer') is not None else None,
                   'question_type': row.get('question_type', []), 'evidence_order': prepared[i][1],
                   'input_tokens': int(lengths[i]),
                   'output_tokens': int((tokens[i] != tokenizer.pad_token_id).sum().item()),
                   'generation_seconds': elapsed / len(batch)}
