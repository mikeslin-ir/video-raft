import time
from study import build, request_for
from utils.metrics import parse_output
from utils.frame_vllm_inference import answer_choices

def generate(engine, requests, rows, c, budget, constrained, options, top_n=None, extract=None):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    settings = [SamplingParams(temperature=c['temperature'], seed=c['seed'], max_tokens=budget, logprobs=top_n,
                               structured_outputs=StructuredOutputsParams(choice=answer_choices(r['options']))
                               if constrained else None) for r in rows]
    start = time.perf_counter()
    outputs = engine.generate(requests, settings, use_tqdm=False, **options)
    seconds = (time.perf_counter() - start) / len(rows)
    if len(outputs) != len(rows):
        raise RuntimeError('vLLM returned an incomplete batch')
    results = []
    for row, out in zip(rows, outputs):
        length = len(out.prompt_token_ids)
        if length > c['max_input_tokens'] or length + budget > c['max_model_len']:
            raise ValueError(f"{row['uid']} exceeds the context budget")
        result = out.outputs[0]
        if constrained and result.text not in answer_choices(row['options']):
            raise ValueError(f"Invalid constrained output for {row['uid']}: {result.text!r}")
        results.append(dict(raw_output=result.text, input_tokens=length, output_tokens=len(result.token_ids),
                            generation_seconds=seconds, finish_reason=result.finish_reason))
        if extract is not None:
            results[-1]['letter_logprobs'] = extract(row, result)
    return results


def infer_batch(rows, c, processor, engine, options, top_n=None, extract=None):
    start = time.perf_counter()
    prepared = [build(row, c) for row in rows]
    requests = [request_for(processor, messages) for messages, _, _ in prepared]
    results = generate(engine, requests, rows, c, c['max_new_tokens'], c['constrained_decoding'], options, top_n, extract)
    for i, (r, row, (_, order, subs)) in enumerate(zip(results, rows, prepared)):
        raw = r['raw_output']
        r.update(parse_output(raw, row['options'], order, c['mode']))
        r.update(uid=row['uid'], video_id=row['video_id'], mode=c['mode'], gold_answer=row['answer'],
                 question_type=row['question_type'], gold_evidence_ids=None if c.get('no_evidence')
                 else row.get('gold_evidence_ids'), evidence_order=order, **subs)
    seconds = (time.perf_counter() - start) / len(rows)
    for r in results:
        r.update(correct=r['prediction'] == r['gold_answer'], wall_seconds=seconds)
    return results


def missing_batches(rows, committed, size):
    missing = [r for r in rows if str(r['uid']) not in committed]
    for i in range(0, len(missing), size):
        yield missing[i:i + size]
