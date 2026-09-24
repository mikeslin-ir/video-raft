import json

import numpy as np
import pytest

from video_raft.segmentation import segment_video

LVBENCH_VIDEO = {
    "key": "q01CUy_gwdU",
    "type": "sport",
    "video_info": {"duration_minutes": 8.0},
    "qa": [
        {
            "uid": 115,
            "question": "What does the woman in red do after she collides with the man?\n"
                        "(A) She walks away\n(B) She calls for help\n"
                        "(C) She picks up things on the ground on her own\n(D) She sits down",
            "answer": "C",
            "question_type": ["event understanding"],
            "time_reference": "02:52-03:08",
        },
        {
            "uid": 120,
            "question": "What does the man do after the second collision?\n"
                        "(A) Runs\n(B) Waves\n(C) Apologizes\n(D) Laughs",
            "answer": "(A)",
            "question_type": ["reasoning"],
            "time_reference": "04:42-05:00",
        },
    ],
}


@pytest.fixture
def lvbench_meta(tmp_path):
    p = tmp_path / "video_info.meta.jsonl"
    p.write_text(json.dumps(LVBENCH_VIDEO) + "\n")
    return p


@pytest.fixture
def clips():
    cs = segment_video("q01CUy_gwdU", 480.0, 30.0)
    for c in cs:
        c.caption = f"scene at {c.span.start:.0f}s"
    return cs


class KeywordEncoder:
    """Deterministic bag-of-words encoder for tests."""

    def __init__(self, vocab):
        self.vocab = {w: i for i, w in enumerate(vocab)}

    def __call__(self, texts):
        out = np.zeros((len(texts), len(self.vocab)))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                if w in self.vocab:
                    out[i, self.vocab[w]] += 1
        return out + 1e-3
