"""Text-model backend boundary; future VLM processing belongs in a separate backend."""


def load_tokenizer(model_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError('solver requires a chat template and EOS token')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_text_model(model_path, **kwargs):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(model_path)
    if getattr(config, 'vision_config', None) is not None:
        raise ValueError('VLM inputs require a future multimodal backend; this backend accepts text LLMs only')
    return AutoModelForCausalLM.from_pretrained(model_path, **kwargs)


def encode_supervised(tokenizer, messages, answer, max_length):
    """Use exactly the inference prefix and mask it; supervise answer plus turn ending."""
    prefix = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    completed = tokenizer.apply_chat_template(
        messages + [{'role': 'assistant', 'content': answer}], tokenize=False,
        add_generation_prompt=False, enable_thinking=False)
    # Some Qwen templates add the empty thinking block only to generation prefixes.
    # Recover the native assistant ending while retaining the exact inference prefix.
    marker = '<|im_start|>assistant\n'
    if not completed.startswith(prefix):
        if marker not in completed or marker not in prefix:
            raise ValueError('chat template cannot align training and inference prefixes')
        body = completed.rsplit(marker, 1)[1]
        if body.startswith('<think>\n\n</think>\n\n'):
            body = body[len('<think>\n\n</think>\n\n'):]
        if not body.startswith(answer):
            raise ValueError('chat template altered the supervised answer')
        completed = prefix + body
    prompt_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    ids = tokenizer(completed, add_special_tokens=False)['input_ids']
    if ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError('tokenization boundary changed at assistant answer')
    if tokenizer.eos_token_id in ids[len(prompt_ids):]:
        end = ids.index(tokenizer.eos_token_id, len(prompt_ids))
        ids = ids[:end + 1]
    if len(ids) > max_length:
        raise ValueError(f'training example has {len(ids)} tokens, exceeds limit {max_length}')
    if len(ids) <= len(prompt_ids) or tokenizer.eos_token_id not in ids[len(prompt_ids):]:
        raise ValueError('supervised target must contain answer tokens and an end-of-turn EOS')
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'labels': [-100] * len(prompt_ids) + ids[len(prompt_ids):]}


class AnswerCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        width = max(len(f['input_ids']) for f in features)
        batch = {key: torch.tensor([f[key] + [padding] * (width - len(f[key])) for f in features])
                for key, padding in [('input_ids', self.pad_token_id), ('attention_mask', 0), ('labels', -100)]}

        if 'evidence_labels' in features[0]:
            from .evidence_training import collate_evidence
            batch.update(collate_evidence(features))
        return batch
