"""WeMM native pooling over text or ordered JPEG frames plus a caption."""
import numpy as np
import gc
import time


def clip_content(clip, frame_count, max_pixels):
    files = clip['frame_files']
    count = min(frame_count, len(files))
    if not count:
        raise ValueError(f"No frames for {clip['clip_id']}")
    indices = [len(files) // 2] if count == 1 else [
        int(i * (len(files) - 1) / (count - 1)) for i in range(count)]
    content = [dict(type='text', text=f"Ordered frames from clip {clip['timestamp']}.")]
    content += [dict(type='image', image=str(files[i]), min_pixels=4096,
                     max_pixels=max_pixels) for i in indices]
    content.append(dict(type='text', text=clip['caption']))
    return content


class WeMMEmbeddings:
    def __init__(self, args):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.args = args
        self.device = torch.device(args.embedding_device)
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('WeMM requires working CUDA; check the installed PyTorch build')
            # Decimal GB. Reserve 1 GiB for CUDA context/non-PyTorch allocations.
            total = torch.cuda.get_device_properties(self.device).total_memory
            budget = min(getattr(args, 'embedding_memory_limit_gb', 45.0)*10**9, total)-1024**3
            if budget <= 0:
                raise ValueError('Embedding memory cap must exceed the 1 GiB safety reserve')
            torch.cuda.set_per_process_memory_fraction(budget/total, self.device)
        self.processor = AutoProcessor.from_pretrained(args.embedding_model, trust_remote_code=True)
        # WeMM pools attention_mask.sum()-1, which requires right padding.
        self.processor.tokenizer.padding_side = 'right'
        self.model = AutoModel.from_pretrained(
            args.embedding_model, trust_remote_code=True, dtype=torch.bfloat16
        ).to(args.embedding_device).eval()

    def _encode_batch(self, contents):
        import torch
        from qwen_vl_utils import process_vision_info
        messages = [[dict(role='user', content=content)] for content in contents]
        texts = [self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False) for conversation in messages]
        images, _ = process_vision_info(messages, image_patch_size=16)
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors='pt')
        if inputs['input_ids'].shape[1] > self.args.embedding_max_length:
            raise ValueError('WeMM input exceeds --embedding-max-length; reduce frames/pixels')
        inputs = inputs.to(self.args.embedding_device)
        with torch.inference_mode():
            vector = self.model.embedding(**inputs, use_cache=False)
            vector = torch.nn.functional.normalize(vector.float(), dim=-1)
        return vector.cpu().numpy()

    def _try_batch(self, contents):
        import torch
        try:
            return self._encode_batch(contents)
        except torch.cuda.OutOfMemoryError:
            # Return first so the exception traceback releases batch tensors.
            return None

    def _encode(self, contents):
        import torch
        if not contents:
            raise ValueError('Cannot encode an empty input list')
        vectors = []
        start = 0
        batch_size = self.args.embedding_batch_size
        while start < len(contents):
            count = min(batch_size, len(contents)-start)
            began = time.monotonic()
            vector = self._try_batch(contents[start:start+count])
            if vector is None:
                gc.collect()
                torch.cuda.empty_cache()
                if count == 1:
                    raise RuntimeError('One WeMM input exceeds the GPU memory budget; reduce frames/pixels')
                batch_size = max(1, count//2)
                print(f'WeMM memory budget reached; retrying with batch size {batch_size}', flush=True)
                continue
            if vector.ndim != 2 or len(vector) != count:
                raise ValueError('WeMM returned an unexpected embedding batch shape')
            vectors.append(vector)
            start += count
            print(f'WeMM embeddings {start}/{len(contents)}; batch={count}, '
                  f'{(time.monotonic()-began)/count:.2f}s/input', flush=True)
        return np.concatenate(vectors, axis=0)

    def encode(self, texts):
        return self._encode([[dict(type='text', text=text)] for text in texts])

    def encode_clips(self, clips):
        return self._encode([clip_content(c, self.args.embedding_frames_per_clip,
                                         self.args.embedding_image_max_pixels) for c in clips])
