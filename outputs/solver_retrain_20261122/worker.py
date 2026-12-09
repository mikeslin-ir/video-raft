"""One vLLM job per GPU, started with an inherited queue lease."""
import argparse
from inspect import getclosurevars
import os
from pathlib import Path
import signal
import time
import traceback
from types import SimpleNamespace

from attempt import failure
from gpu_policy import Policy, memory_plan, snapshot
from journal import commit_batch, predictions
from study import build, control_uids, dataset, now, read, request_for, save
from utils.frame_vllm_inference import answer_choices, load_frame_solver
from utils.metrics import parse_output


def load_model(c):
    import vllm
    if vllm.__version__ != '0.11.2' or c['engine'] != 'vllm' or c.get('blocked'):
        raise ValueError('Expected an eligible pinned vLLM configuration')
    args = SimpleNamespace(**c)
    predict = load_frame_solver(args, c['limit_mm_per_prompt']['image'])
    # The repo exposes a predict closure. Reuse its initialized solver and exact
    # LoRARequest to support custom system messages, empty evidence and V4 retries.
    captured = getclosurevars(predict).nonlocals
    solver = captured['solver']
    return solver.processor, solver.engine, captured['generation_options'], args.runtime


def generate(engine, requests, rows, c, budget, constrained, options):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    settings = [SamplingParams(temperature=c['temperature'], seed=c['seed'], max_tokens=budget,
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
    return results


def infer_batch(rows, c, processor, engine, options):
    start = time.perf_counter()
    prepared = [build(row, c) for row in rows]
    requests = [request_for(processor, messages) for messages, _, _ in prepared]
    results = generate(engine, requests, rows, c, c['max_new_tokens'], c['constrained_decoding'], options)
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


def execute(out, lock_fd):
    if os.fstat(lock_fd).st_ino != (out / 'job.lock').stat().st_ino:
        raise RuntimeError('Expected scheduler job lock')
    c = read(out / 'run_config.json')
    status_path = out / 'status.json'
    s = read(status_path)
    initial_seconds = s.get('wall_seconds', 0)
    started = time.perf_counter()

    def checkpoint(**changes):
        s.update(changes, updated=now(), wall_seconds=initial_seconds + time.perf_counter() - started)
        save(status_path, s)

    try:
        gpu = os.environ.get('SOLVER_INPUT_GPU_UUID')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not gpu or gpu != s['gpu']:
            raise RuntimeError(f"SOLVER_INPUT_GPU_UUID {gpu!r} does not match assigned GPU {s['gpu']!r}")
        if not (visible.isascii() and visible.isdecimal()):
            raise RuntimeError(f'CUDA_VISIBLE_DEVICES must be a single GPU index, got {visible!r}')
        rows = dataset(c['dataset'])
        blind_uids = control_uids(c, rows)
        prior = predictions(out / 'predictions.jsonl', repair=True)
        expected = {str(r['uid']): r for r in rows}
        for uid, result in prior.items():
            row = expected[uid]
            if (result['gold_answer'], result['video_id']) != (row['answer'], row['video_id']):
                raise ValueError(f'{uid}: existing prediction metadata mismatch')
        correct = sum(r['correct'] for r in prior.values())
        checkpoint(done=len(prior), correct=correct, pid=os.getpid())
        device = snapshot()['devices'].get(gpu, {})
        if device.get('index') != int(visible):
            raise RuntimeError(f'CUDA_VISIBLE_DEVICES index {visible} does not match {gpu} '
                               f"(nvidia-smi index: {device.get('index', 'missing')})")
        c.update(cuda_visible_devices=visible, gpu_uuid=gpu)
        save(out / 'run_config.json', c)
        if len(prior) < len(rows):
            admission = s.get('admission', {})
            policy = Policy(admission.get('allow_shared', False), admission.get('min_free_gib', 40))
            available = memory_plan(device, admission.get('headroom_gib', 5))
            if (not policy.qualifies(gpu, device) or
                    (admission and (not available or available['gpu_memory_utilization']
                                    < admission['gpu_memory_utilization']))):
                checkpoint(state='queued', last_event='GPU occupancy changed before loading')
                return
            if c['variant'].startswith('train-'):
                from train_evidence import run_training
                split = c['variant']=='train-B3' and any(f.get('kind')=='oom' for f in s.get('failures',[]))
                checkpoint(split_backward=split)
                run_training(c['variant'].split('-')[1], split_backward=split, smoke_steps=c.get('smoke_steps'))
                checkpoint(state='complete', done=c.get('smoke_steps',len(rows)), finished=now())
                return
            loader, infer = load_model, infer_batch
            if c['variant'] in ('scores','reference'):
                from scoring import score_model, score_batch
                loader, infer = score_model, score_batch
            processor, engine, options, runtime = loader(c)
            c.update(runtime=runtime)
            save(out / 'run_config.json', c)
            for batch in missing_batches(rows, prior, c['commit_batch_size']):
                results = infer(batch, c, processor, engine, options)
                blind_rows = [r for r in batch if r['uid'] in blind_uids]
                if blind_rows:
                    controls = infer_batch(blind_rows, dict(c, no_evidence=True), processor, engine, options)
                    by_uid = {r['uid']: r for r in results}
                    for blind in controls:
                        result = by_uid[blind['uid']]
                        result.update(no_evidence_prediction=blind['prediction'],
                                      no_evidence_raw_output=blind['raw_output'],
                                      no_evidence_wall_seconds=blind['wall_seconds'],
                                      no_evidence_input_tokens=blind['input_tokens'])
                commit_batch(out / 'predictions.jsonl', prior, results)
                correct += sum(r['correct'] for r in results)
                checkpoint(done=len(prior), correct=correct)
        checkpoint(state='complete', finished=now())
    except KeyboardInterrupt:
        checkpoint(state='queued', last_event='Worker interrupted')
    except Exception:
        error = traceback.format_exc()
        checkpoint(**failure(out, s, error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('lock_fd', type=int)
    args = parser.parse_args()
    def interrupted(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    execute(args.out, args.lock_fd)
