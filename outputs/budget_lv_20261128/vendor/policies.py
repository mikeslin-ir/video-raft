import math
import torch
from torch import nn
from torch.nn import functional as F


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


class Policy(EvidencePolicy):
    def __init__(self, dim, width):
        super().__init__(dim, width)
        del self.selected
        self.rank = nn.Embedding(32, width)
        nn.init.normal_(self.rank.weight, std=.02)
        self.encoder.enable_nested_tensor = False
        self.encoder.use_nested_tensor = False

    def forward(self, query, clips, meta, valid):
        tokens = self.clip(clips) + self.metadata(meta) + self.rank(torch.arange(clips.size(1)))
        padding = ~F.pad(valid, (1,0), value=True)
        hidden = self.encoder(torch.cat([self.query(query)[:,None], tokens], 1), src_key_padding_mask=padding)
        return self.score(hidden[:,1:]).squeeze(-1).masked_fill(~valid, -torch.inf)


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


def select(scores, arm, budget=8):
    if arm != 'C':
        return tuple(sorted(scores.argsort(descending=True,stable=True)[:budget].tolist()))
    chosen = set(range(budget))
    low = scores[:budget].argsort(stable=True)[:2].tolist()
    high = scores[budget:].argsort(descending=True,stable=True)[:2].tolist()
    for i,j in zip(low,high):
        j += budget
        if scores[j] <= scores[i]:
            break
        chosen.remove(i)
        chosen.add(j)
    return tuple(sorted(chosen))
