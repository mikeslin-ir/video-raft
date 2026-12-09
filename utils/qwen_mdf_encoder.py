"""Frozen Qwen3-VL vision-only frame features for MDF; no language decoder."""
import hashlib
import json
from pathlib import Path

DEFAULT_MODEL = Path('/home/ccchu/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b')
PREFIX = 'model.visual.'


def linear_patch_forward(module, hidden_states):
    """Same non-overlapping patch projection, implemented with GEMM.

    This avoids the PyTorch 2.9 Conv3d performance regression. Floating-point
    reduction order can differ, so this backend has a distinct cache protocol.
    """
    import torch.nn.functional as F
    width = module.in_channels * module.temporal_patch_size * module.patch_size**2
    if hidden_states.ndim != 2 or hidden_states.shape[1] != width:
        raise ValueError('Unexpected flattened Qwen patch layout')
    return F.linear(hidden_states.to(module.proj.weight.dtype),
                    module.proj.weight.reshape(module.embed_dim, width), module.proj.bias)


def enable_linear_patch(model):
    from types import MethodType
    patch = model.patch_embed
    conv = patch.proj
    kernel = (patch.temporal_patch_size, patch.patch_size, patch.patch_size)
    if not (tuple(conv.kernel_size) == tuple(conv.stride) == kernel and
            not any(conv.padding) and conv.groups == 1 and all(d == 1 for d in conv.dilation)):
        raise ValueError('Linear projection requires independent non-overlapping patches')
    patch.forward = MethodType(linear_patch_forward, patch)


def vision_checkpoint(path):
    path = Path(path).expanduser().resolve()
    config = json.loads((path/'config.json').read_text())
    if config.get('model_type') != 'qwen3_vl':
        raise ValueError('Qwen MDF requires a local Qwen3-VL checkpoint')
    index = json.loads((path/'model.safetensors.index.json').read_text())
    weights = {k: v for k, v in index['weight_map'].items() if k.startswith(PREFIX)}
    if not weights:
        raise ValueError('No Qwen3-VL visual weights found in checkpoint')
    manifests = [(name, (path/name).stat().st_size, (path/name).stat().st_mtime_ns)
                 for name in sorted(set(weights.values()))]
    fingerprint = hashlib.sha256(json.dumps([
        config, weights, manifests, (path/'preprocessor_config.json').read_text()
    ], sort_keys=True).encode()).hexdigest()
    return path, config, weights, fingerprint


def pool_frame_tokens(hidden_states, grid):
    """One mean vector per independent image, before Qwen's spatial merger."""
    import torch
    if grid.ndim != 2 or grid.shape[1] != 3 or not torch.all(grid[:, 0] == 1):
        raise ValueError('MDF expects independent images with temporal grid size one')
    sizes = grid.prod(dim=-1).tolist()
    if min(sizes) < 1 or sum(sizes) != hidden_states.shape[0]:
        raise ValueError('Qwen visual token counts do not match image grids')
    return torch.stack([tokens.float().mean(dim=0) for tokens in hidden_states.split(sizes)])


class QwenMDFEncoder:
    def __init__(self, path, device, batch_size, max_pixels, patch_embed='conv3d'):
        import torch
        from safetensors import safe_open
        from transformers import AutoImageProcessor
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        path, config, weights, _ = vision_checkpoint(path)
        vision_config = Qwen3VLVisionConfig(**config['vision_config'])
        vision_config._attn_implementation = 'sdpa'
        self.model = Qwen3VLVisionModel(vision_config)
        # Read only visual tensors, even when their shard also holds LM weights.
        state = {}
        for shard in sorted(set(weights.values())):
            with safe_open(path/shard, framework='pt', device='cpu') as handle:
                for name, filename in weights.items():
                    if filename == shard:
                        state[name[len(PREFIX):]] = handle.get_tensor(name).to(torch.bfloat16)
        self.model.load_state_dict(state, strict=True, assign=True)
        del state
        # Cast weights only; retain FP32 rotary-frequency buffers as initialized.
        self.model = self.model.to(device=device).eval()
        self.model.requires_grad_(False)
        if patch_embed == 'linear':
            enable_linear_patch(self.model)
        elif patch_embed != 'conv3d':
            raise ValueError(f'Unknown Qwen patch embedding backend: {patch_embed}')
        # Keep the entire image: aspect-ratio-preserving resize, no center crop.
        self.processor = AutoImageProcessor.from_pretrained(
            str(path), local_files_only=True,
            size={'shortest_edge': min(65536, max_pixels), 'longest_edge': max_pixels})
        self.device, self.batch_size = device, batch_size
        print(f'MDF: loaded Qwen3-VL vision encoder ({len(weights)} tensors, '
              f'{sum(p.numel() for p in self.model.parameters()):,} parameters); '
              'final pre-merger token mean, no language decoder', flush=True)

    def encode(self, files):
        import numpy as np
        import torch
        from PIL import Image

        features = []
        with torch.inference_mode():
            for offset in range(0, len(files), self.batch_size):
                images = []
                for path in files[offset:offset+self.batch_size]:
                    with Image.open(path) as image:
                        images.append(image.convert('RGB'))
                try:
                    inputs = self.processor(images=images, return_tensors='pt')
                    grid = inputs['image_grid_thw'].to(self.device)
                    pixels = inputs['pixel_values'].to(self.device, dtype=torch.bfloat16)
                    output = self.model(hidden_states=pixels, grid_thw=grid)
                    features.append(pool_frame_tokens(output.last_hidden_state, grid).cpu().numpy())
                finally:
                    for image in images:
                        image.close()
        return np.concatenate(features)
