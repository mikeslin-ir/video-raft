"""Batched base-model or frozen LoRA inference using the same saved-frame/SFT prompt renderer."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

from .frame_inference import build_frame_prompt, prepare_vision_inputs
from .metrics import parse_output


def answer_choices(options):
    # The grammar receives every valid label, never the ground-truth answer.
    return [f'Answer: {label}' for label in sorted(options)]


def load_frame_solver(args, max_images, *, with_shutdown=False):
    from data_script.filter_cgbench_vts import VLLMSolver
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    engine_options = {'enforce_eager': True} if getattr(args, 'enforce_eager', False) else {}
    generation_options = {}
    if getattr(args, 'adapter', None):
        from vllm.lora.request import LoRARequest
        adapter = Path(args.adapter).resolve()
        config = json.loads((adapter / 'adapter_config.json').read_text())
        if Path(config['base_model_name_or_path']).resolve() != Path(args.model).resolve():
            raise ValueError('adapter base model differs from --model')
        if config.get('rank_pattern') or config.get('alpha_pattern'):
            raise ValueError('per-module LoRA scaling is unsupported in this evaluator')
        engine_options.update(enable_lora=True, max_lora_rank=config['r'], tokenizer=str(adapter))
        generation_options['lora_request'] = LoRARequest('qa_solver', 1, str(adapter))
    settings = SimpleNamespace(**{**vars(args), 'revision': None,
                                 'frame_caps': [max_images], 'answer_decoding': 'choice'})
    solver = VLLMSolver(settings, **engine_options)
    args.runtime = {**solver.runtime, 'engine': 'vllm', 'input_format': 'saved-jpeg-images',
                    'max_images_per_question': max_images, 'resample_frames': False,
                    'prompt_renderer': 'utils.frame_inference.build_frame_prompt',
                    'structured_output': 'Answer: <valid option label>' if args.constrained_decoding else None}
    sampling_cache = {}
    def predict(examples):
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start:start + args.batch_size]
            began = time.perf_counter()
            prepared = [build_frame_prompt(row, args) for row in batch]
            requests, sampling = [], []
            for row, (messages, _) in zip(batch, prepared):
                prompt = solver.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                images = prepare_vision_inputs([messages])['images']
                requests.append(dict(prompt=prompt, multi_modal_data={'image': images}))
                labels = tuple(answer_choices(row['options']))
                if labels not in sampling_cache:
                    constraint = StructuredOutputsParams(choice=list(labels)) if args.constrained_decoding else None
                    sampling_cache[labels] = SamplingParams(temperature=0, max_tokens=args.max_new_tokens,
                                                           seed=args.seed, structured_outputs=constraint)
                sampling.append(sampling_cache[labels])
            outputs = solver.engine.generate(requests, sampling, use_tqdm=False, **generation_options)
            elapsed = time.perf_counter() - began
            if len(outputs) != len(batch):
                raise RuntimeError('vLLM returned the wrong number of outputs')
            for row, (_, order), output in zip(batch, prepared, outputs):
                n = len(output.prompt_token_ids)
                if n > args.max_input_tokens:
                    raise ValueError(f"{row['uid']}: {n} input tokens exceeds limit; no truncation allowed")
                result = output.outputs[0]
                parsed = parse_output(result.text, row['options'], order, args.mode)
                if args.constrained_decoding and not parsed['answer_format_valid']:
                    raise RuntimeError(f'Invalid constrained response: {result.text!r}')
                yield {**parsed, 'mode': args.mode, 'uid': row['uid'], 'video_id': row['video_id'],
                       'raw_output': result.text, 'gold_answer': row.get('answer'),
                       'correct': parsed['prediction'] == row['answer'] if row.get('answer') else None,
                       'gold_evidence_ids': row.get('gold_evidence_ids'),
                       'question_type': row.get('question_type', []), 'evidence_order': order,
                       'input_tokens': n, 'output_tokens': len(result.token_ids),
                       'generation_seconds': elapsed / len(batch), 'finish_reason': result.finish_reason}
            print(f'Completed {start + len(batch)}/{len(examples)} questions; batch_seconds={elapsed:.2f}', flush=True)

    if with_shutdown:
        return predict, solver.engine.llm_engine.engine_core.shutdown
    return predict


def generate(examples, args):
    max_images = max(sum(len(e['frame_paths']) for e in row['evidence']) for row in examples)
    yield from load_frame_solver(args, max_images)(examples)
