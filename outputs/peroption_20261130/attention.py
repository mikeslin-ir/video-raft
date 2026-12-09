"""CPU cross-attention on frozen joint queries, frame tokens and sentence tokens."""
import numpy as np
import torch
from torch import nn

from fit import CFG

SPEC = CFG['attention']
WIDTH = SPEC['sketch_width']


def sketch_matrix(dim):
    """Fixed signed channel folding, shared by queries and tokens of one encoder."""
    rng = np.random.default_rng(SPEC['sketch_seed'] + dim)
    buckets = rng.permutation(dim) % WIDTH
    signs = rng.choice([-1, 1], dim)
    mat = np.zeros((dim, WIDTH), np.float32)
    mat[np.arange(dim), buckets] = signs * np.sqrt(WIDTH)
    return mat


class TokenBuilder:
    """Serialize each clip's projected tokens once, preserving all token positions."""
    def __init__(self, queries, clips, clip_rows, lengths, dim, frames):
        self.matrix = sketch_matrix(dim)
        self.queries = np.zeros((len(queries), 8, WIDTH), np.float16)
        for i, query in enumerate(queries):
            self.queries[i, :len(query)] = query @ self.matrix
        self.lengths = np.asarray(lengths, dtype=np.int32)
        longest = max(lengths)
        self.tokens = np.zeros((clips, longest, WIDTH + int(frames)), np.float16)
        self.cosine = np.zeros((*clip_rows.shape, 8, longest), np.float16)

    def add(self, row, tokens, seconds=None):
        n = len(tokens)
        assert n == self.lengths[row] and n > 0
        self.tokens[row, :n, :WIDTH] = tokens @ self.matrix
        if seconds is not None:
            t = np.asarray(seconds, dtype=np.float32)
            assert len(t) == n and (np.diff(t) >= 0).all()
            self.tokens[row, :n, WIDTH] = (t - t[0]) / max(t[-1] - t[0], 1.)

    def fields(self, name):
        return {name + '_' + key: getattr(self, key) for key in ('tokens', 'queries', 'lengths', 'cosine')}


class TokenBank:
    def __init__(self, file):
        self.rows = torch.from_numpy(file['clip_rows']).long()
        self.streams = [tuple(torch.from_numpy(file[name + '_' + key])
                              for key in ('queries', 'tokens', 'lengths', 'cosine'))
                        for name in ('frame', 'sentence')]

    def batch(self, indices):
        rows = self.rows[indices]
        return [(queries[indices].float(), tokens[rows].float(), lengths[rows], cosine[indices].float())
                for queries, tokens, lengths, cosine in self.streams]


class CrossAttention(nn.Module):
    """One head per modality. The cosine residual retains the full frozen embedding match."""
    def __init__(self, frames):
        super().__init__()
        dim = WIDTH + int(frames)
        self.query = nn.Linear(WIDTH, SPEC['key_width'], bias=False)
        self.key = nn.Linear(dim, SPEC['key_width'], bias=False)
        self.value = nn.Linear(dim, SPEC['value_width'], bias=False)

    def forward(self, query, tokens, lengths, cosine):
        # B questions, C clips, O options, T frame/sentence positions.
        q = self.query(query)
        k = self.key(tokens)
        logits = q[:, None] @ k.transpose(-1, -2) / q.size(-1)**0.5
        cosine = SPEC['cosine_scale'] * cosine
        mask = torch.arange(k.size(2)) < lengths[..., None]
        weights = (logits + cosine).masked_fill(~mask[:, :, None], -torch.inf).softmax(-1)
        context = weights @ self.value(tokens)
        return torch.cat([context, (weights * cosine).sum(-1, keepdim=True)], dim=-1)
