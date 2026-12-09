"""Assistant-target CE (answer or evidence + answer), skipping prompt logits."""
import torch
from transformers import Trainer


class AnswerOnlyTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preserve the previous Qwen3-VL mean-loss / accumulation behavior.
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels']
        # A logit at position t predicts the label at t+1. Keep the union of
        # supervised positions across the batch; other rows remain masked.
        shifted = labels[:, 1:]
        positions = torch.where((shifted != -100).any(dim=0))[0]
        if positions.numel() == 0:
            raise ValueError('Answer-only batch has no supervised next-token labels')
        forward = {k: v for k, v in inputs.items() if k != 'labels'}
        outputs = model(**forward, logits_to_keep=positions, use_cache=False)
        logits = outputs.logits.float()
        targets = shifted.index_select(1, positions).to(logits.device)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        outputs.loss = loss
        return (loss, outputs) if return_outputs else loss
