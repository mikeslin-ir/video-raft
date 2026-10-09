"""Shared LoRA trainer for answer-supervised evidence settings."""
import hashlib
import json
import os
from pathlib import Path
from .data import load_examples
from .supervision import check_disjoint, supervised_record
from .modeling import load_tokenizer, load_text_model, encode_supervised, AnswerCollator


def prepare_records(args):
    train = load_examples(args.train, split=getattr(args, 'split', None))
    validation = (load_examples(args.validation, split=getattr(args, 'validation_split', None))
                  if args.validation else [])
    check_disjoint(train, validation)
    if getattr(args, 'backend', 'text') == 'video':
        from .video_training import prepare_video_records
        return prepare_video_records(args, train, validation)
    return [[supervised_record(row, args.mode, args.evidence_order, args.seed)
             for row in records] for records in (train, validation)]


def train(args, prepared):
    import torch
    import transformers
    import peft
    from transformers import Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    if args.report_to == 'wandb':
        import wandb  # Fail before loading model weights if dependency is missing.

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if not torch.cuda.is_available():
        raise ValueError('training requires CUDA; use --preview for a CPU-only data check')
    torch.cuda.set_device(local_rank)
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 unavailable; select --precision fp16 or fp32')
    set_seed(args.seed)
    video = getattr(args, 'backend', 'text') == 'video'
    if video:
        from .video_training import load_training_backend
        model, tokenizer, collator, targets = load_training_backend(args)
        tokenized = prepared  # Frames are loaded lazily through the shared disk cache.
    else:
        tokenizer = load_tokenizer(args.model)
        tokenizer.padding_side = 'right'
        tokenized = []
        for records in prepared:
            encoded = []
            for row in records:
                try:
                    item = encode_supervised(tokenizer, row['messages'], row['target'], args.max_length)
                    if args.mode in ('raft', 'evidence-answer'):
                        from .evidence_training import evidence_features
                        prompt_length = next(i for i, label in enumerate(item['labels']) if label != -100)
                        item.update(evidence_features(tokenizer, item['input_ids'][:prompt_length], row['evidence_labels']))
                    encoded.append(item)
                except ValueError as error:
                    raise ValueError(f"{row['uid']}: {error}") from error
            tokenized.append(encoded)
        model = load_text_model(args.model, torch_dtype={'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.precision])
        context = getattr(model.config, 'max_position_embeddings', args.max_length)
        if any(len(row['input_ids']) > context for split in tokenized for row in split):
            raise ValueError('training sequence exceeds model context window')
        collator = AnswerCollator(tokenizer.pad_token_id)
        targets = 'all-linear'
    model.config.use_cache = False
    if video:
        model.config.text_config.use_cache = False
    joint = args.mode in ('raft', 'evidence-answer')
    if joint:
        from .evidence_training import attach_evidence_head, EvidenceTrainer
        if targets == 'all-linear':
            targets = [name for name, module in model.named_modules()
                       if isinstance(module, torch.nn.Linear) and module is not model.get_output_embeddings()]
        attach_evidence_head(model)
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=targets, modules_to_save=['evidence_head'] if joint else None))
    output = Path(args.out)
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        optim='adamw_torch', lr_scheduler_type=args.lr_scheduler,
        warmup_steps=0, warmup_ratio=args.warmup_ratio, weight_decay=args.weight_decay, bf16=args.precision == 'bf16', fp16=args.precision == 'fp16',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch' if tokenized[1] else 'no', save_strategy='epoch', save_total_limit=2,
        load_best_model_at_end=bool(tokenized[1]), metric_for_best_model='eval_loss', greater_is_better=False,
        logging_steps=args.logging_steps, report_to=args.report_to, run_name=args.run_name, seed=args.seed, data_seed=args.seed,
        ddp_find_unused_parameters=False, remove_unused_columns=False, label_names=['labels'],
        prediction_loss_only=True,
    )
    trainer_class = EvidenceTrainer if joint else Trainer
    trainer = trainer_class(model=model, args=training_args, train_dataset=tokenized[0], eval_dataset=tokenized[1] or None,
                      data_collator=collator, processing_class=tokenizer,
                      **({'evidence_loss_weight': args.evidence_loss_weight} if joint else {}))
    config = {**vars(args), 'output_format': 'raft' if joint else 'answer-only',
              'objective': 'sft_ce_plus_candidate_bce' if joint else 'answer_ce', 'backend': 'video' if video else 'text', 'enable_thinking': False,
              'optimizer': 'adamw_torch', 'lora_target_modules': targets,
              'train_examples': len(prepared[0]), 'validation_examples': len(prepared[1]),
              'world_size': int(os.environ.get('WORLD_SIZE', '1')),
              'train_sha256': hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
              'validation_sha256': hashlib.sha256(Path(args.validation).read_bytes()).hexdigest() if args.validation else None,
              'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__}}
    if video:
        config['evidence_pool_sha256'] = hashlib.sha256(Path(args.evidence_pool).read_bytes()).hexdigest()
    if args.resume:
        previous_path = Path(args.resume).parent / 'training_config.json'
        if not previous_path.is_file():
            raise ValueError('resume requires the original training_config.json alongside checkpoints')
        previous = json.loads(previous_path.read_text())
        if previous.get('mode') == 'evidence-answer':
            previous['mode'] = 'raft'
        if config.get('mode') == 'evidence-answer':
            config['mode'] = 'raft'
        keys = ('model', 'mode', 'evidence_loss_weight', 'objective', 'train_sha256', 'validation_sha256', 'evidence_order', 'seed',
                'max_length', 'lora_rank', 'lora_alpha', 'lora_dropout', 'precision',
                'split', 'validation_split', 'optimizer', 'lora_target_modules',
                'lr_scheduler', 'warmup_ratio', 'weight_decay', 'learning_rate',
                'epochs', 'max_steps', 'batch_size', 'gradient_accumulation_steps', 'world_size')
        if video or previous.get('backend', 'text') != config['backend']:
            keys += ('backend', 'evidence_pool_sha256', 'video_fps', 'video_max_frames',
                     'video_max_pixels', 'include_captions')
        changed = [key for key in keys if previous.get(key) != config.get(key)]
        if changed:
            raise ValueError(f'resume configuration mismatch: {changed}')
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        (output / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
    # One W&B run on global rank zero; Trainer's callback logs step metrics.
    if args.report_to == 'wandb' and trainer.is_world_process_zero():
        wandb.init(project=os.environ.get('WANDB_PROJECT', 'video-raft'),
                   name=args.run_name or output.name, dir=str(output), config=config)
    result = trainer.train(resume_from_checkpoint=args.resume)
    validation_metrics = trainer.evaluate() if tokenized[1] else {}
    trainer.save_model(str(output / 'adapter'))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / 'adapter')
        (output / 'adapter' / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
        (output / 'metrics.json').write_text(json.dumps({'train': result.metrics, 'validation': validation_metrics}, indent=2) + '\n')
        (output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2) + '\n')
    trainer.save_state()
    if args.report_to == 'wandb' and trainer.is_world_process_zero():
        wandb.finish()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
