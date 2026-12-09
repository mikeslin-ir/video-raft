"""Archived runtimes and shared GPU text encoding for the probe and LVBench."""
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from s7 import PER, check

sys.path.insert(0, str(PER))
from corpus import QENV, SIGENV

PYTHON = {'qwen': QENV, 'siglip': SIGENV}
VERSIONS = {'qwen': ('2.9.1+cu126', '5.2.0'), 'siglip': ('2.6.0+cu124', '4.57.6')}
BATCH = 48
WIDTH = {'qwen': 2560, 'siglip': 1152}


def runtime(name):
    actual = (version('torch'), version('transformers'))
    check(Path(sys.executable).samefile(PYTHON[name]) and actual == VERSIONS[name],
          f'{name} requires {PYTHON[name]} with {VERSIONS[name]}, got {sys.executable} with {actual}')
    return dict(python=PYTHON[name], torch=actual[0], transformers=actual[1])


def batch_encoder(name):
    runtime(name)
    from encode import Frozen, SNAPSHOT, input_text, normalized
    if name == 'qwen':
        from data_script.construct_evidence import Embeddings
        model = Embeddings(SimpleNamespace(embedding_batch_size=BATCH, embedding_max_length=8192,
                                           embedding_device='cuda:0', embedding_model=str(SNAPSHOT)))
        check(str(model.model.dtype) == 'torch.bfloat16', 'Qwen snapshot dtype')
        encode = model.encode
    else:
        model = Frozen('siglip', 'cuda:0')
        check(str(model.dtype) == 'torch.float16', 'SigLIP dtype')
        def encode(seq):
            return model.texts(seq)[0]

    def run(items):
        check(0 < len(items) <= BATCH, 'Encoder batch size')
        raw = normalized(encode([input_text(role, text, name) for role, text in items]))
        check(raw.shape == (len(items), WIDTH[name]), 'Encoder output shape')
        return raw
    return run
