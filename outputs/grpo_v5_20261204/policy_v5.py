"""Ragged question policy. All public pair indices refer to retrieval rank."""
import torch
from torch import nn
from v5_common import check


def finite(*values):
    if any(not torch.isfinite(torch.as_tensor(v)).all() for v in values):
        raise FloatingPointError('Non-finite selector value')


def pair_indices(rank, live):
    storage = live.nonzero().flatten()
    storage = storage[rank[storage].argsort()]
    ranks = rank[storage]
    check(2 <= len(storage) <= 32 and len(ranks.unique()) == len(storage), 'Invalid live ranks')
    ij = torch.triu_indices(len(storage), len(storage), offset=1, device=rank.device)
    return storage[ij], ranks[ij].T


def pool(x, mask):
    # x [clip,frame,...], mask [clip,frame]
    mask = mask.reshape(*mask.shape, *([1]*(x.ndim-2)))
    count = mask.sum(1)
    avg = x.masked_fill(~mask, 0.).sum(1) / count.clamp_min(1)
    high = x.masked_fill(~mask, -torch.inf).amax(1).masked_fill(count == 0, 0.)
    return avg, high


class PairPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.siglip = nn.Parameter(torch.ones(1152))
        self.qwen = nn.Parameter(torch.ones(2560))
        width = 3*5*2 + 3  # thirds x token kinds x moments, caption, sentence mean/max
        self.option = nn.Sequential(nn.Linear(width, 32), nn.GELU())
        self.project = nn.Linear(width+64+13+2, 64)
        self.transformer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0., activation='gelu',
                                                      batch_first=True, norm_first=True)
        self.pair = nn.Sequential(nn.Linear(128+1+64, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)

    def forward(self, f):
        live = f['valid'].any(1)
        (i, j), pairs = pair_indices(f['rank'], live)
        visual = f['images'] @ (f['joint_sig'] * self.siglip).T
        thirds = (3*f['time']).long().clamp(0, 2)
        matches = []
        for third in range(3):
            for pooled in pool(visual, f['valid'] & (thirds == third)):
                matches.append(pooled.transpose(1, 2))
        query = torch.cat([f['stem_qwen'][None], f['joint_qwen']])*self.qwen
        caption = f['caption'] @ query.T
        sentences = pool(f['sentences'] @ query.T, f['sentence_valid'])
        matches.extend(x[..., None] for x in (caption, *sentences))
        matched = torch.cat(matches, dim=-1)
        options = self.option(matched[:, 1:])
        times = f['meta'][:, 1:3]
        clips = self.project(torch.cat([matched[:, 0], options.mean(1), options.amax(1),
                                        f['standard'], times], dim=-1))
        states = self.transformer(clips[None], src_key_padding_mask=~live[None])[0]
        joint = options[i]*options[j]
        separation = (times[i].mean(1)-times[j].mean(1)).abs()[:, None]
        inputs = torch.cat([states[i]+states[j], (states[i]-states[j]).abs(), separation,
                            joint.mean(1), joint.amax(1)], dim=1)
        prior = f['scale'] * (f['s1'][i] + f['s1'][j])
        scores = prior + self.pair(inputs).flatten().double()
        finite(scores, prior)
        return scores, prior, pairs


DEFAULT_PROPOSAL = (.85, .10, .05)
WIDE_PROPOSAL = (.65, .10, .25)


def next_proposal(distinct):
    return WIDE_PROPOSAL if distinct < 6 else DEFAULT_PROPOSAL


def exploration(pairs, ranks, s1, proposal=DEFAULT_PROPOSAL):
    # Sort live ranks first so equal S1 scores break ties by retrieval rank.
    live = pairs.unique(sorted=True)
    storage = ranks.argsort(stable=True)
    # Padded storage can repeat a live rank, so callers pass live entries only.
    check(torch.equal(ranks[storage], live), 'S1 rank binding')
    top = live[s1[storage].argsort(descending=True, stable=True)[:16]]
    orientations = torch.isin(pairs, top).sum(1).double()
    return proposal[1] * orientations / (len(top)*(len(live)-1)) + proposal[2]/len(pairs)


def mixture(scores, exploration_mass, proposal=DEFAULT_PROPOSAL):
    finite(scores)
    return proposal[0]*scores.softmax(0) + exploration_mass


def advantages(draws, greedy):
    r = torch.as_tensor(draws, dtype=torch.double)
    check(r.shape == (8,), 'Expected eight rewards')
    return r - .5*(greedy + (r.sum()-r)/7)


def kl(p, q):
    return (p*(p.log()-q.log())).sum()


def objective(p, initial, snapshot, indices, advantage):
    ratio = p[indices]/snapshot[indices]
    adv = advantage.detach()
    pg = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
    penalty = kl(p, initial)
    finite(pg, penalty, ratio)
    return pg+.02*penalty, pg, penalty, ratio


def snapshot_check(ratio):
    finite(ratio)
    check(torch.equal(ratio, torch.ones_like(ratio)), 'Initial snapshot ratios differ from one')


def aligned_scores(displayed, shifts):
    import numpy as np
    check(len(displayed) == len(shifts) == len(set(shifts)) > 0, 'Incomplete rotations')
    values = np.asarray(displayed, dtype=float)
    check(values.ndim == 2 and values.shape[1] >= 2, 'Invalid option scores')
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite reader score')
    return np.mean([np.roll(v, k) for v, k in zip(values, shifts)], axis=0)


def reward(displayed, shifts, gold):
    import numpy as np
    from math import tanh
    aligned = aligned_scores(displayed, shifts)
    check(0 <= gold < len(aligned), 'Invalid answer index')
    return tanh(float(aligned[gold]-np.delete(aligned, gold).max())/2), int(aligned.argmax())
