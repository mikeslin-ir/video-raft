from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing as mp
import os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F


HUB = Path('/data1/ccchu/hf-cache/hub')


MODELS = {
    'clip': HUB / 'models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41',
    'siglip': HUB / 'models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3',
}


LIMIT = {'clip': 77, 'siglip': 64}


VARIANTS = ('question', 'question_options')


def processor(name):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MODELS[name], local_files_only=True, use_fast=False)


def lengths(proc, texts):
    ids = proc.tokenizer(texts, truncation=False, padding=False, verbose=False)['input_ids']
    return [len(seq) for seq in ids]


class Frozen:
    def __init__(self, name, device):
        import torch
        from transformers import CLIPModel, SiglipModel
        self.proc = processor(name)
        self.name = name
        self.device = device
        self.dtype = torch.float16 if device == 'cuda:0' else torch.float32
        cls = CLIPModel if name == 'clip' else SiglipModel
        self.model = cls.from_pretrained(MODELS[name], local_files_only=True, dtype=self.dtype)
        self.model.to(device).eval().requires_grad_(False)

    def images(self, paths):
        import torch
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert('RGB'))
        pixels = self.proc(images=images, return_tensors='pt')['pixel_values']
        with torch.inference_mode():
            values = self.model.get_image_features(pixel_values=pixels.to(self.device, self.dtype))
        return values.float().cpu().numpy()

    def texts(self, texts):
        import torch
        n = lengths(self.proc, texts)
        tokens = self.proc(text=texts, padding='max_length', max_length=LIMIT[self.name],
                           truncation=True, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            values = self.model.get_text_features(**tokens)
        return values.float().cpu().numpy(), n


def normalized(values):
    x = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('Invalid encoder output')
    return np.asarray(x / norms, dtype='<f2')


def batches(seq, size):
    for start in range(0, len(seq), size):
        yield seq[start:start + size]


def question_texts(q):
    # encoder_check/pools.build formats these inline, inside its validation pool loop.
    question = q['question'].strip()
    options = ' '.join(f'{k}. {q["options"][k]}' for k in sorted(q['options']))
    return dict(zip(VARIANTS, (question, f'{question} Options: {options}'), strict=True))


class ImageBatch:
    """Decode and preprocess in CPU workers with the pinned slow HF processor."""
    def __init__(self, key):
        self.key = key
        self.proc = None

    def __call__(self, paths, pixels=None):
        if self.proc is None:
            self.proc = processor(self.key).image_processor
        # Bound temporary RGB and float32 arrays per decoder. Match Frozen's fp16 input.
        offset = 0
        for group in batches(paths, 16):
            images = []
            for path in group:
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
            block = self.proc(images=images, return_tensors='pt')['pixel_values']
            if pixels is None:
                pixels = torch.empty((len(paths), *block.shape[1:]), dtype=torch.float16)
            pixels[offset:offset+len(group)].copy_(block)
            offset += len(group)
        return paths, pixels


def init_decoder(key, buffers, shape):
    # Spawned decoder processes own no CUDA context, DB connection or GPU lease.
    global decoder, slots
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(1)
    decoder = ImageBatch(key)
    slots = [torch.from_numpy(np.frombuffer(buf, dtype=np.float16).reshape(shape)) for buf in buffers]


def decode_into(slot, paths):
    decoder(paths, slots[slot][:len(paths)])


def image_loader(paths, key, workers, pin=True):
    size, side = (256,224) if key == 'clip' else (128,384)
    chunks = iter(batches(paths, size))
    if not workers:
        decode = ImageBatch(key)
        for names in chunks:
            _, pixels = decode(names)
            yield names, pixels.pin_memory() if pin else pixels
        return

    # Only small path lists cross the process pipes. One fixed shared batch per
    # outstanding task bounds RAM. Copy to pinned host memory before recycling.
    ctx = mp.get_context('spawn')
    count = min(workers, (len(paths)+size-1)//size)
    if not count:
        return
    shape = (size, 3, side, side)
    buffers = [ctx.RawArray('H', int(np.prod(shape))) for _ in range(count)]
    slots = [torch.from_numpy(np.frombuffer(buf, dtype=np.float16).reshape(shape)) for buf in buffers]
    with ProcessPoolExecutor(count, mp_context=ctx, initializer=init_decoder,
                             initargs=(key,buffers,shape)) as pool:
        pending = {}
        def submit(slot):
            names = next(chunks, None)
            if names:
                future = pool.submit(decode_into, slot, names)
                pending[future] = (slot,names)
        for slot in range(count):
            submit(slot)
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                future.result()
                slot,names = pending.pop(future)
                pixels = slots[slot][:len(names)]
                yield names, pixels.pin_memory() if pin else pixels
                submit(slot)


@torch.inference_mode()
def image_vectors(frozen, paths, key, workers):
    for names, pixels in image_loader(paths, key, workers):
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            features = frozen.model.get_image_features(pixel_values=pixels.to(frozen.device, non_blocking=True))
        yield names, features.float().cpu().numpy()


def inputs(provider,p,device):
    images,question,caption = provider.vectors(p)
    def norm(x):
        return F.normalize(x.to(device),dim=-1)
    meta = torch.tensor([p.seconds,p.slots,p.positions,p.ranks],device=device)
    return dict(images=norm(images),question=norm(question),meta=meta,
                caption=norm(caption) if caption is not None else None)
