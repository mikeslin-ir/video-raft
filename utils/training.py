"""Shared LoRA trainer for answer-supervised evidence settings."""
import hashlib
import json
import os
from pathlib import Path
from .data import load_examples
from .supervision import check_disjoint, supervised_messages
from .modeling import load_tokenizer, load_text_model, encode_supervised, AnswerCollator


def prepare_records(args):
    train = load_examples(args.train)
    validation = load_examples(args.validation)
    check_disjoint(train, validation)
    prepared = []
    for records in (train, validation):
        prepared.append([{'uid': row['uid'], 'messages': messages, 'target': target, 'evidence_order': order}
                         for row in records
                         for messages, target, order in [supervised_messages(row, args.setting, args.evidence_order, args.seed)]])
    return prepared


def train(args, prepared):
    import torch
    import transformers
    import peft
    from transformers import Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if not torch.cuda.is_available():
        raise ValueError('training requires CUDA; use --preview for a CPU-only data check')
    torch.cuda.set_device(local_rank)
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 unavailable; select --precision fp16 or fp32')
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = 'right'
    tokenized = []
    for records in prepared:
        encoded = []
        for row in records:
            try:
                encoded.append(encode_supervised(tokenizer, row['messages'], row['target'], args.max_length))
            except ValueError as error:
                raise ValueError(f"{row['uid']}: {error}") from error
        tokenized.append(encoded)
    model = load_text_model(args.model, torch_dtype={'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.precision])
    context = getattr(model.config, 'max_position_embeddings', args.max_length)
    if any(len(row['input_ids']) > context for split in tokenized for row in split):
        raise ValueError('training sequence exceeds model context window')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    output = Path(args.out)
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        warmup_ratio=0.03, weight_decay=0.01, bf16=args.precision == 'bf16', fp16=args.precision == 'fp16',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        logging_steps=1, report_to='none', seed=args.seed, data_seed=args.seed,
        ddp_find_unused_parameters=False, remove_unused_columns=False, label_names=['labels'],
        prediction_loss_only=True,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized[0], eval_dataset=tokenized[1],
                      data_collator=AnswerCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    config = {**vars(args), 'output_format': 'answer-only', 'backend': 'text', 'enable_thinking': False,
              'world_size': int(os.environ.get('WORLD_SIZE', '1')),
              'train_sha256': hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
              'validation_sha256': hashlib.sha256(Path(args.validation).read_bytes()).hexdigest(),
              'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__}}
    if args.resume:
        previous_path = Path(args.resume).parent / 'training_config.json'
        if not previous_path.is_file():
            raise ValueError('resume requires the original training_config.json alongside checkpoints')
        previous = json.loads(previous_path.read_text())
        keys = ('model', 'setting', 'train_sha256', 'validation_sha256', 'evidence_order', 'seed',
                'max_length', 'lora_rank', 'lora_alpha', 'lora_dropout', 'precision')
        changed = [key for key in keys if previous.get(key) != config.get(key)]
        if changed:
            raise ValueError(f'resume configuration mismatch: {changed}')
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        (output / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
    result = trainer.train(resume_from_checkpoint=args.resume)
    validation_metrics = trainer.evaluate()
    trainer.save_model(str(output / 'adapter'))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / 'adapter')
        (output / 'adapter' / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
        (output / 'metrics.json').write_text(json.dumps({'train': result.metrics, 'validation': validation_metrics}, indent=2) + '\n')
        (output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2) + '\n')
    trainer.save_state()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
