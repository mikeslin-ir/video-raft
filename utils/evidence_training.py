"""Per-candidate binary evidence objective in addition to serialized-output SFT."""


def evidence_features(tokenizer, prompt_ids, labels):
    """Locate E-labels after multimodal expansion, using only the input prompt."""
    positions = []
    cursor = 0
    for i in range(1, len(labels) + 1):
        needle = tokenizer(f'[E{i} |', add_special_tokens=False)['input_ids']
        matches = [j for j in range(cursor, len(prompt_ids) - len(needle) + 1)
                   if prompt_ids[j:j + len(needle)] == needle]
        if len(matches) != 1:
            raise ValueError(f'expected one unambiguous [E{i} | timestamp] evidence marker in prompt')
        cursor = matches[0] + len(needle)
        positions.append(cursor - 1)
    if not positions or any(label not in (0, 1) for label in labels):
        raise ValueError('evidence labels must be a nonempty binary vector')
    return dict(evidence_positions=positions, evidence_labels=labels,
                evidence_context_position=len(prompt_ids) - 1)


def collate_evidence(features):
    import torch
    width = max(len(row['evidence_labels']) for row in features)
    return {
        'evidence_positions': torch.tensor([row['evidence_positions'] + [0] *
            (width - len(row['evidence_labels'])) for row in features]),
        'evidence_labels': torch.tensor([row['evidence_labels'] + [-100] *
            (width - len(row['evidence_labels'])) for row in features], dtype=torch.float32),
        'evidence_context_position': torch.tensor([row['evidence_context_position'] for row in features]),
    }


def attach_evidence_head(model):
    """Train/save a small head conditioned on candidate identity and the whole prompt.

    Candidate marker states distinguish E1, E2, ...; the final prompt state sees
    every candidate, including later clips. Neither state sees the gold output.
    """
    import torch
    config = getattr(model.config, 'text_config', model.config)
    hidden = config.hidden_size
    embedding = model.get_input_embeddings().weight
    model.evidence_head = torch.nn.Sequential(
        torch.nn.Linear(2 * hidden, 256), torch.nn.GELU(), torch.nn.Linear(256, 1)
    ).to(device=embedding.device, dtype=embedding.dtype)


def candidate_binary_loss(logits, labels):
    """Section 10: sum candidate BCE per question, then average questions."""
    import torch.nn.functional as F
    valid = labels != -100
    losses = F.binary_cross_entropy_with_logits(logits.float(), labels.clamp_min(0).float(), reduction='none')
    return (losses * valid).sum(dim=-1).mean()


# Imported only during model training; data previews remain dependency-light.
from transformers import Trainer


class EvidenceTrainer(Trainer):
    def __init__(self, *args, evidence_loss_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.evidence_loss_weight = evidence_loss_weight
        # We normalize each objective ourselves; Trainer must scale accumulation.
        self.model_accepts_loss_kwargs = False
        self._objective_metrics = {}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        import torch
        inputs = dict(inputs)
        positions = inputs.pop('evidence_positions')
        labels = inputs.pop('evidence_labels')
        context_position = inputs.pop('evidence_context_position')
        outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[-1]
        batch = torch.arange(hidden.shape[0], device=hidden.device)
        candidates = hidden[batch[:, None], positions]
        context = hidden[batch, context_position][:, None, :].expand_as(candidates)
        base = self.accelerator.unwrap_model(model).get_base_model()
        features = torch.cat((candidates, context), dim=-1)
        # PEFT may promote saved trainable modules to FP32.
        head = base.evidence_head
        active_head = head.modules_to_save[head.active_adapter] if hasattr(head, 'modules_to_save') else head
        dtype = next(active_head.parameters()).dtype
        logits = head(features.to(dtype)).squeeze(-1)
        binary_loss = candidate_binary_loss(logits, labels)
        loss = outputs.loss + self.evidence_loss_weight * binary_loss
        phase = '' if model.training else 'eval_'
        for key, value in [('sft_loss', outputs.loss), ('evidence_bce', binary_loss)]:
            total, count = self._objective_metrics.get(phase + key, (0.0, 0))
            self._objective_metrics[phase + key] = (total + value.detach().float(), count + 1)
        if return_outputs:
            # Avoid retaining all layer activations for evaluation output handling.
            return loss, {'loss': loss, 'logits': outputs.logits}
        return loss

    def log(self, logs, *args, **kwargs):
        import torch
        phase = 'eval_' if any(key.startswith('eval_') for key in logs) else ''
        for key in list(self._objective_metrics):
            if key.startswith('eval_') != bool(phase):
                continue
            total, count = self._objective_metrics.pop(key)
            totals = torch.stack((total, total.new_tensor(count)))
            totals = self.accelerator.reduce(totals, reduction='sum')
            logs[key] = (totals[0] / totals[1]).item()
        super().log(logs, *args, **kwargs)
