import os
import time

class VLLMSolver:
    """One GPU per process; native vLLM batching without custom model patches."""
    def __init__(self, args, **engine_options):
        import torch
        import transformers
        import vllm
        from transformers import AutoProcessor, AutoConfig
        from vllm import LLM
        self.args = args
        self.processor = AutoProcessor.from_pretrained(engine_options.get('tokenizer', args.model), revision=args.revision)
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        self.engine = LLM(
            model=args.model, revision=args.revision, dtype='bfloat16', tensor_parallel_size=1,
            max_model_len=args.max_input_tokens + args.max_new_tokens,
            max_num_seqs=args.batch_size, max_num_batched_tokens=32768,
            gpu_memory_utilization=args.gpu_memory_utilization,
            limit_mm_per_prompt={'image': max(args.frame_caps), 'video': 0},
            mm_processor_kwargs={'do_resize': False, 'min_pixels': 4096,
                                 'max_pixels': args.image_max_pixels},
            mm_processor_cache_gb=0, enable_prefix_caching=False, seed=args.seed,
            generation_config='vllm', **engine_options)
        self.sampling_cache = {}
        self.runtime = dict(torch=torch.__version__, transformers=transformers.__version__,
                            vllm=vllm.__version__, model_commit=getattr(config, '_commit_hash', None),
                            cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'))

    def sampling_for_options(self, options):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        # Only option labels enter the grammar; the gold answer is never supplied.
        labels = tuple(sorted(options)) if self.args.answer_decoding == 'choice' else ()
        if labels not in self.sampling_cache:
            constraint = StructuredOutputsParams(choice=list(labels)) if labels else None
            self.sampling_cache[labels] = SamplingParams(
                temperature=0, max_tokens=self.args.max_new_tokens, seed=self.args.seed,
                structured_outputs=constraint)
        return self.sampling_cache[labels]

    def predict_batch(self, items):
        from qwen_vl_utils import process_vision_info
        began = time.perf_counter()
        requests = []
        for row, frames in items:
            messages = build_messages(row, frames, self.args.image_max_pixels, getattr(self.args, 'prompt_style', 'original'))
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            request = dict(prompt=prompt)
            if frames:
                images, _ = process_vision_info([messages], image_patch_size=16)
                request['multi_modal_data'] = {'image': images}
            requests.append(request)
        # vLLM rejects overlong prompts; truncation is deliberately never enabled.
        sampling = [self.sampling_for_options(row['options']) for row, _ in items]
        outputs = self.engine.generate(requests, sampling, use_tqdm=False)
        elapsed = time.perf_counter() - began
        records = []
        for (row, _), output in zip(items, outputs):
            if (self.args.answer_decoding == 'choice'
                    and output.outputs[0].text not in row['options']):
                raise RuntimeError(f'Constrained decoder returned invalid option: {output.outputs[0].text!r}')
            n = len(output.prompt_token_ids)
            if n > self.args.max_input_tokens:
                raise ValueError(f'Input has {n} tokens; exceeds budget. No truncation allowed.')
            records.append(dict(raw_output=output.outputs[0].text, input_tokens=n,
                                output_tokens=len(output.outputs[0].token_ids),
                                seconds=elapsed / len(items), batch_seconds=elapsed,
                                batch_size=len(items), finish_reason=output.outputs[0].finish_reason))
        return records
