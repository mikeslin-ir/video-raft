"""CLIP/Qwen-based, per-clip adaptation of Sealing's Most Dominant Frames sampler.

Reference: declare-lab/Sealing, clip_and_git/src/preprocessing/datautils/utils.py.
Uses its interior local cosine mean and [i-W, i+W) suppression. Adaptations:
clamp adaptive W to >=1, fill a depleted selection to K distinct frames, and
return chronological order. No question, option, caption or answer is an input.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

MODEL = 'openai/clip-vit-base-patch16'
REVISION = '57c216476eefef5ab752ec549e440a49ae4ae5f3'
PROTOCOL = 'clip-mdf-local-mean-v1'


def select_mdf_indices(features, count=6, alpha=2.5):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError('MDF requires a nonempty finite frame feature matrix')
    if count < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('MDF count and alpha must be positive')
    n = len(features)
    count = min(count, n)
    width = max(1, int(n / (alpha * count)))
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError('MDF received a zero-norm visual feature')
    features = features / norms
    similarity = features @ features.T
    scores = np.zeros(n, dtype=np.float32)
    for i in range(width, n - width):
        # Subtract the actual self-similarity to avoid rounding error.
        scores[i] = (similarity[i, i-width:i+width].sum() - similarity[i, i]) / (2*width-1)
    order = np.argsort(-scores, kind='stable')
    available = np.ones(n, dtype=bool)
    chosen = []
    for i in order:
        if available[i]:
            chosen.append(int(i))
            available[max(0, i-width):min(n, i+width)] = False
            if len(chosen) == count:
                break
    fallback = count - len(chosen)
    if fallback:
        chosen.extend(int(i) for i in order if int(i) not in chosen)
        chosen = chosen[:count]
    return sorted(chosen), scores.tolist(), width, fallback


def sampling_config(args):
    if getattr(args, 'frame_sampler', 'uniform') != 'mdf':
        return {'method': 'uniform'}
    if getattr(args, 'mdf_encoder', 'clip') == 'qwen3-vl':
        from utils.qwen_mdf_encoder import vision_checkpoint
        path, _, _, fingerprint = vision_checkpoint(args.mdf_qwen_model)
        config = dict(method='mdf', protocol='qwen3-vl-mdf-premerger-mean-v1',
                    model=str(path), checkpoint_fingerprint=fingerprint,
                    alpha=args.mdf_alpha, feature='normalized_mean_final_premerger_tokens',
                    precision='bfloat16_weights_float32_rotary_and_pooling', attention='sdpa',
                    max_pixels=args.mdf_image_max_pixels, min_pixels=min(65536, args.mdf_image_max_pixels),
                    frame_order='chronological', fallback='highest_score_unselected',
                    batch_size=args.mdf_batch_size)
        if getattr(args, 'mdf_patch_embed', 'conv3d') == 'linear':
            config.update(protocol='qwen3-vl-mdf-premerger-mean-linear-v1', patch_embed='linear')
        return config
    return dict(method='mdf', protocol=PROTOCOL, model=MODEL, revision=REVISION,
                alpha=args.mdf_alpha, feature='normalized_vision_pooler_output',
                precision='float32', frame_order='chronological',
                fallback='highest_score_unselected', batch_size=args.mdf_batch_size)


class MDFSampler:
    def __init__(self, args):
        self.config = sampling_config(args)
        self.device = args.embedding_device
        self.batch_size = args.mdf_batch_size
        self.model_cache = args.mdf_model_cache
        self.cache = args.out / 'frame_sampling'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.encoder = getattr(args, 'mdf_encoder', 'clip')
        self.qwen_encoder = None

    def encode(self, files):
        if self.encoder == 'qwen3-vl':
            if self.qwen_encoder is None:
                from utils.qwen_mdf_encoder import QwenMDFEncoder
                self.qwen_encoder = QwenMDFEncoder(self.config['model'], self.device,
                                                  self.batch_size, self.config['max_pixels'],
                                                  self.config.get('patch_embed', 'conv3d'))
            return self.qwen_encoder.encode(files)
        import torch
        from PIL import Image
        if self.model is None:
            from transformers import CLIPImageProcessor, CLIPVisionModel
            kwargs = dict(revision=REVISION, cache_dir=str(self.model_cache), local_files_only=True)
            self.processor = CLIPImageProcessor.from_pretrained(MODEL, **kwargs)
            self.model = CLIPVisionModel.from_pretrained(MODEL, **kwargs).to(self.device).eval()
        features = []
        with torch.inference_mode():
            for offset in range(0, len(files), self.batch_size):
                images = []
                for file in files[offset:offset+self.batch_size]:
                    with Image.open(file) as image:
                        images.append(image.convert('RGB'))
                try:
                    pixels = self.processor(images=images, return_tensors='pt')['pixel_values'].to(self.device)
                    features.append(self.model(pixel_values=pixels).pooler_output.float().cpu().numpy())
                finally:
                    for image in images:
                        image.close()
        return np.concatenate(features)

    def select(self, clip, count):
        files = clip['frame_files']
        if not files or count < 1:
            raise ValueError('MDF requires frames and a positive frame budget')
        manifest = [(p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in files]
        signature = hashlib.sha256(json.dumps([self.config, count, manifest], sort_keys=True).encode()).hexdigest()
        cache = self.cache / f'{signature}.json'
        if cache.exists():
            result = json.loads(cache.read_text())
        else:
            started = time.monotonic()
            if len(files) <= count:
                indices, scores, width, fallback = list(range(len(files))), None, 0, 0
            else:
                indices, scores, width, fallback = select_mdf_indices(self.encode(files), count, self.config['alpha'])
            result = dict(signature=signature, **self.config, candidate_count=len(files),
                          indices=indices, scores=scores, window=width, fallback_count=fallback)
            temp = cache.with_suffix(f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(result) + '\n')
            temp.replace(cache)
            print(f'MDF {self.encoder}: {clip["clip_id"]}, {len(files)} candidates -> '
                  f'{len(indices)} frames, {time.monotonic()-started:.1f}s', flush=True)
        indices = result['indices']
        if (result['signature'] != signature or indices != sorted(set(indices)) or
                len(indices) != min(count, len(files)) or min(indices) < 0 or max(indices) >= len(files)):
            raise ValueError(f'Invalid MDF selection cache: {cache}')
        metadata = {k: v for k, v in result.items() if k != 'scores'}
        return [files[i] for i in indices], metadata
