import torch
from torch import nn
from torch.nn import functional as F
from paths import FEATURES as ART

class Data:
    def __init__(self, split, K=32):
        assert K==32
        self.split = split
        self.__dict__.update(torch.load(ART/f'features-{split}.pt',weights_only=True,mmap=True))
        self.ids = list(map(tuple,self.ids))

    def inputs(self, ix):
        return self.q[ix],self.clips[ix].float(),self.meta[ix],self.valid[ix]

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
