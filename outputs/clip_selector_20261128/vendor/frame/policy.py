"""Question-conditioned Plackett–Luce frame policy and training objectives."""
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Selector(nn.Module):
    def __init__(self, input_width, cfg):
        super().__init__()
        d = cfg['width']
        self.image = nn.Linear(input_width,d)
        self.text = nn.Linear(input_width,d)
        self.caption = nn.Linear(input_width,d,bias=False) if cfg['caption'] else None
        self.time = nn.Embedding(1024,d)
        self.slot = nn.Embedding(8,d)
        self.position = nn.Embedding(128,d)
        self.rank = nn.Embedding(33,d) if cfg.get('rank_input', True) else None
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d,cfg['heads'],4*d,dropout=0.,
                                    activation='gelu',batch_first=True,norm_first=True) for _ in range(cfg['layers'])])
        self.norm = nn.LayerNorm(d)
        self.query = nn.Linear(d,d)
        self.key = nn.Linear(d,d)
        self.prior = cfg.get('prior', 'residual')
        if self.prior == 'residual':
            self.prior_scale = (1 - cfg['alpha']) / cfg['tau']
            self.prior_gate = nn.Parameter(torch.ones(())) if cfg.get('prior_learnable', True) else 1.
            nn.init.zeros_(self.key.weight)
            nn.init.zeros_(self.key.bias)
        elif self.prior != 'none':
            raise ValueError(f'Unknown similarity prior {self.prior!r}')

    def forward(self, images, question, meta, caption=None):
        sec,slot,pos = meta[:3]
        h = self.image(images) + self.time((sec//10).clamp(max=1023)) + self.slot(slot)
        h = h + self.position(pos.clamp(max=127))
        if self.rank is not None:
            h = h + self.rank(meta[3])
        if self.caption is not None:
            h = h + self.caption(caption)
        h = torch.cat((self.text(question)[None],h))[None]
        for layer in self.layers:
            h = layer(h)
        tokens = self.norm(h[0])
        residual = self.key(tokens[1:]) @ self.query(tokens[0]) / math.sqrt(tokens.shape[-1])
        if self.prior == 'none':
            return residual
        return self.prior_gate * similarity_prior(images @ question, self.prior_scale) + residual


def similarity_prior(sim, scale):
    # Scaling in double preserves the ordering of adjacent float32 cosine values.
    return sim.double() * scale


def budget_groups(clip_sizes, mode):
    """Contiguous (frame slice, number of draws) pairs in solver clip order."""
    if mode == 'shared':
        return [(slice(0, sum(clip_sizes)), min(48, sum(clip_sizes)))]
    if mode != 'per_clip':
        raise ValueError(f'Unknown frame budget mode {mode!r}')
    groups = []
    start = 0
    for size in clip_sizes:
        if size:
            groups.append((slice(start, start + size), min(6, size)))
        start += size
    return groups


def warm_loss(logits, sim, labels, cfg, groups):
    alpha = cfg['alpha']
    clue = labels
    if cfg.get('budget_mode', 'per_clip') == 'shared':
        alpha = alpha if labels.any() else 0.
        clue = labels * cfg['clue_scale']
    target_scores = (alpha * clue + (1-alpha) * sim) / cfg['tau']
    losses = [F.kl_div(logits[g].log_softmax(0), target_scores[g].softmax(0), reduction='sum')
              for g, _ in groups]
    return torch.stack(losses).mean()


def select(logits, groups):
    return torch.cat([g.start + logits[g].argsort(descending=True, stable=True)[:k]
                      for g, k in groups])


def sample(logits, group, generator, groups):
    # Independent exponential races, with draw order retained inside each clip.
    noise = torch.empty((group, len(logits)), device=logits.device, dtype=torch.float64)
    noise.exponential_(generator=generator)
    races = logits.detach() - noise.log()
    return torch.cat([g.start + races[:, g].argsort(dim=-1, descending=True)[:, :k]
                      for g, k in groups], dim=1)


def sequential(logits, actions, groups):
    terms = []
    for (g, k), draws in zip(groups, actions.split([k for _, k in groups], dim=1), strict=True):
        local = draws - g.start
        scores = logits[g]
        picked = F.one_hot(local, num_classes=len(scores))
        mask = (picked.cumsum(1) - picked).bool()
        denom = scores.view(1, 1, -1).masked_fill(mask, -torch.inf).logsumexp(-1)
        terms.append(scores[local] - denom)
    return torch.cat(terms, dim=1)


def advantages(reward, hits, cfg, deadzone, groups):
    relative = reward-reward[0]
    centered = relative-relative.mean()
    std = relative.std(unbiased=False)
    below = centered.abs().max().item() < deadzone
    aset = torch.where(centered.abs()<deadzone,0.,centered)/std.clamp_min(max(cfg['adv_std_floor'],1e-8))
    parts = hits.split([k for _, k in groups], dim=1)
    frame = torch.cat([(h-h.mean(-1,keepdim=True))/(h.std(-1,keepdim=True,unbiased=False)+1e-8)
                       for h in parts], dim=1)
    return cfg['lambda_set']*aset[:,None]+cfg['lambda_frame']*frame, below


class KLGuard:
    def __init__(self, cfg):
        self.limit = cfg['delta_kl']
        self.window = cfg['kl_calibration_steps']
        self.samples = []
        self.rollbacks = 0

    def finish(self, kl, model, optimizer, previous):
        limit = self.limit
        if limit == 'auto' and len(self.samples) >= self.window:
            limit = float(np.quantile(self.samples,.99))
        if not math.isfinite(kl) or (limit != 'auto' and kl > limit):
            model.load_state_dict(previous[0])
            optimizer.load_state_dict(previous[1])
            self.rollbacks += 1
            return True, limit
        if self.limit == 'auto' and len(self.samples)<self.window:
            self.samples.append(kl)
        return False,limit


def grpo_step(model, optimizer, x, actions, rewards, labels, cfg, deadzone, guard, groups):
    with torch.no_grad():
        old = model(**x)
        old_lp = sequential(old,actions,groups)
        hits = labels[actions]
        adv,below = advantages(rewards,hits,cfg,deadzone,groups)
    previous = copy.deepcopy((model.state_dict(),optimizer.state_dict()))
    for _ in range(cfg['ppo_passes']):
        ratio = (sequential(model(**x),actions,groups)-old_lp).exp()
        clipped = ratio.clamp(1-cfg['epsilon'],1+cfg['epsilon'])
        loss = -torch.minimum(ratio*adv,clipped*adv).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        new = model(**x).double()
        # Sum the categorical KLs/entropies of the independent first draws.
        logps = [(new[g].log_softmax(0), old[g].double().log_softmax(0)) for g, _ in groups]
        kl = max(float(sum((p.exp() * (p-q)).sum() for p,q in logps)), 0.)
        entropy = float(-sum((q.exp()*q).sum() for _,q in logps))
    rolled,limit = guard.finish(kl,model,optimizer,previous)
    return dict(reward_mean=float(rewards.mean()),reward_std=float(rewards.std(unbiased=False)),
                below_deadzone_share=float(below),inclue_share=float(hits.mean()),entropy=entropy,
                kl=kl if math.isfinite(kl) else None,delta_kl=limit,rollback=rolled,rollbacks=guard.rollbacks,
                sampled_set_logp_mean=float(old_lp.sum(-1).mean()))
