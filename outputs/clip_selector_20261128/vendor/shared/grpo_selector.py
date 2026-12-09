"""Fixed-budget evidence selection and binary QA reward training."""
import torch
from torch import nn


class EvidencePolicy(nn.Module):
    def __init__(self, feature_dim, width=256, visual_dim=0):
        super().__init__()
        self.query = nn.Linear(feature_dim, width)
        self.clip = nn.Linear(feature_dim, width)
        self.metadata = nn.Linear(4, width)
        self.selected = nn.Embedding(2, width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3)
        self.score = nn.Linear(width, 1)

        if visual_dim:
            self.frame = nn.Sequential(nn.Linear(visual_dim, width, bias=False), nn.LayerNorm(width))

    def forward(self, query, clips, metadata, mask, frames=None, valid=None):
        # Inputs share one question across rollouts. The mask differs at each pick.
        q = self.query(query).view(1, 1, -1).expand(len(mask), -1, -1)
        evidence = self.clip(clips) + self.metadata(metadata) + self.selected(mask.long())
        if frames is not None:
            images = self.frame(frames.float())
            scores = (images * q[0, 0]).sum(-1) / images.size(-1) ** .5
            weights = scores.masked_fill(~valid, -torch.inf).softmax(-1)
            evidence = evidence + (weights.unsqueeze(-1) * images).sum(1)
        hidden = self.encoder(torch.cat([q, evidence], dim=1))
        return self.score(hidden[:, 1:]).squeeze(-1).masked_fill(mask, -torch.inf)

    def rollout(self, features, k, group=1, actions=None, greedy=False):
        q, clips, meta, *visual = features
        if not 1 <= k <= len(clips):
            raise ValueError('invalid evidence budget')
        mask = torch.zeros(group, len(clips), dtype=torch.bool, device=q.device)
        picks, logps = [], []
        for t in range(k):
            dist = torch.distributions.Categorical(logits=self(q, clips, meta, mask, *visual))
            if actions is not None:
                pick = actions[:, t]
            else:
                pick = dist.logits.argmax(-1) if greedy else dist.sample()
            logps.append(dist.log_prob(pick))
            picks.append(pick)
            mask = mask.scatter(1, pick[:, None], True)
        return torch.stack(picks, 1), torch.stack(logps, 1)


def solve_rollouts(row, picks, predict, cache):
    """Cache scope: one immutable manifest, solver and prompt configuration per run."""
    keys = [(row['uid'], tuple(sorted(indices))) for indices in picks]
    missing = list(dict.fromkeys(key for key in keys if key not in cache))
    requests = [{**row, 'evidence': [row['evidence'][i] for i in indices]} for _, indices in missing]
    if requests:
        answers = list(predict(requests))
        if len(answers) != len(requests):
            raise RuntimeError('solver batch size mismatch')
        for key, answer in zip(missing, answers):
            if answer['uid'] != row['uid'] or answer['prediction'] not in row['options']:
                raise ValueError('invalid solver prediction')
            cache[key] = answer['prediction']
    return [cache[key] for key in keys]


def train_question(policy, optimizer, features, row, predict, cache, args):
    with torch.no_grad():
        actions, old = policy.rollout(features, args.k, args.group)
    picks = actions.tolist()
    previous = len(cache)
    answers = solve_rollouts(row, picks, predict, cache)
    rollout_calls = len(cache) - previous
    rewards = old.new_tensor([a == row['answer'] for a in answers])
    std = rewards.std(unbiased=False)
    mixed = std.item() > 0
    advantage = ((rewards - rewards.mean()) / std if mixed else torch.zeros_like(rewards))[:, None]
    mode = getattr(args, 'clip_credit', 'none')
    details = {}
    if mode != 'none':
        from .grpo_clip_rewards import observed_swap_credit, retriever_swap_credit
        if mode == 'observed-swap':
            credit, details = observed_swap_credit(picks, answers, row['answer'])
        elif mode == 'retriever-swap':
            credit, details = retriever_swap_credit(row, picks, answers, predict, cache)
        else:
            raise ValueError(f'unknown clip credit mode {mode}')
        advantage = advantage + args.clip_credit_weight * old.new_tensor(credit)
        details.update(clip_credit=credit, rollout_solver_inputs=rollout_calls,
                       extra_solver_inputs=len(cache) - previous - rollout_calls)
    updated = mixed if mode == 'none' else bool(advantage.any().item())
    if updated:
        for _ in range(args.updates):
            _, current = policy.rollout(features, args.k, args.group, actions=actions)
            ratio = (current - old).exp()
            objective = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
            optimizer.zero_grad()
            (-objective.mean()).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
    return dict(rewards=rewards.tolist(), updated=updated, answers=answers, **details,
                selected_clip_ids=[[row['evidence'][i]['clip_id'] for i in subset] for subset in picks])
