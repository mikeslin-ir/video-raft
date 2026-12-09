"""Constrained first-letter log probabilities from one prefill per view."""
import math
import random
import re
from functools import lru_cache
from types import SimpleNamespace
from options import label_ids, permute, rotation, shifts
from study import PERMUTED, build, render, request_for
from utils.prompting import simple_question_header, uses_candidate_layout


def score_model(c):
    import vllm
    from vllm.lora.request import LoRARequest
    from data_script.filter_cgbench_vts import VLLMSolver
    from study import read
    from pathlib import Path

    assert vllm.__version__ == '0.11.2'
    adapter = Path(c['adapter'])
    cfg = read(adapter/'adapter_config.json')
    assert Path(cfg['base_model_name_or_path']).resolve() == Path(c['model']).resolve()
    args = SimpleNamespace(**c, revision=None, frame_caps=[c['limit_mm_per_prompt']['image']])
    solver = VLLMSolver(args, enforce_eager=True, enable_lora=True, tokenizer=str(adapter),
                        max_lora_rank=cfg['r'], logprobs_mode='processed_logprobs')
    return (solver.processor, solver.engine, {'lora_request':LoRARequest('qa_solver', 1, str(adapter))},
            dict(solver.runtime, logprobs_mode='processed_logprobs'))


def views(row, c):
    n = len(row['options'])
    conditions = ['NE'] if c['variant']=='reference' else ['E','NE']
    templates = {cond:build(row,dict(c,no_evidence=cond=='NE'))[0] for cond in conditions}
    for shift in (shifts(n) if c['dataset'] in PERMUTED and c['variant']=='scores' else [0]):
        order = rotation(n, shift)
        displayed = permute(row, order)
        for cond in conditions:
            messages = templates[cond]
            if shift and uses_candidate_layout(row):
                # Only the first text block contains options. Keep every JPEG,
                # caption and evidence identifier exactly as in the V0 renderer.
                system, user = messages
                header = dict(type='text',text=simple_question_header(displayed))
                messages = [system,dict(user,content=[header,*user['content'][1:]])]
            elif shift:
                messages = build(displayed,dict(c,no_evidence=cond=='NE'))[0]
            yield shift, cond, order, messages

    if c['dataset']=='VG' and c['variant']=='scores':
        # CG validation lacks K=4. Score one real four-choice blind prompt
        # per validation UID to fit K=4 without touching held-out data.
        subset = random.Random('NE-K4:'+row['uid']).sample(range(n),4)
        opts = {chr(65+i):row['options'][chr(65+j)] for i,j in enumerate(subset)}
        stem = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*',row['question'],maxsplit=1)[0]
        blind_row = dict(row,options=opts,question=stem,answer=None)
        yield None,'calibration_ne4',subset,build(blind_row,dict(c,no_evidence=True))[0]


@lru_cache(None)
def archived_d1():
    from journal import predictions
    from study import SOURCE
    return predictions(SOURCE/'runs/V0/D1/predictions.jsonl')


def diagnose_disagreement(row, record, c, processor, engine, options):
    """Replay only divergent D1 rows with the original V0 grammar for attribution."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from utils.frame_vllm_inference import answer_choices
    old = archived_d1()[row['uid']]
    if record['prediction']==old['prediction']:
        return
    msg = build(row,c)[0]
    sampling = SamplingParams(temperature=0, seed=c['seed'], max_tokens=c['max_new_tokens'],
               structured_outputs=StructuredOutputsParams(choice=answer_choices(row['options'])))
    out, = engine.generate([request_for(processor,msg)],[sampling],use_tqdm=False,**options)
    replay = out.outputs[0]
    canonical = processor.tokenizer.encode(replay.text,add_special_tokens=False)
    tokens = list(replay.token_ids)
    if tokens and tokens[-1]==processor.tokenizer.eos_token_id:
        tokens.pop()
    if replay.text!=old['raw_output']:
        reason = 'V0 grammar replay differs from the archived generation'
    elif tokens!=canonical:
        reason = 'V0 grammar chose a different tokenization of the answer string'
    else:
        reason = 'same canonical answer path; divergence between prefix prefill and constrained decode'
    record['parity_replay'] = dict(reason=reason, archived=old['raw_output'], replay=replay.text,
                                   replay_tokens=list(replay.token_ids),canonical_tokens=canonical)


def score_batch(rows, c, processor, engine, options, sampling=None):
    if sampling is None:
        from vllm import SamplingParams as sampling
    results = []
    requests, settings, slots = [], [], []

    def flush():
        outputs = engine.generate(requests, settings, use_tqdm=False, **options)
        if len(outputs) != len(slots):
            raise ValueError('incomplete score batch')
        for output, (cell, cond, tokens) in zip(outputs, slots):
            if len(output.prompt_token_ids) > c['max_input_tokens'] + 2:
                raise ValueError('prompt exceeds input budget')
            dist = output.outputs[0].logprobs[0]
            scores = [float(dist[t].logprob) for t in tokens]
            if not all(map(math.isfinite,scores)) or abs(sum(map(math.exp,scores))-1) > 1e-4:
                raise ValueError('expected complete, normalized valid-label logprobs')
            cell[cond] = scores
        requests.clear()
        settings.clear()
        slots.clear()

    for row in rows:
        labels = sorted(row['options'])
        tokens = label_ids(processor.tokenizer, labels)
        record = dict(uid=row['uid'], video_id=row['video_id'], gold_answer=row['answer'],
                      gold_in_pool=bool(set(row['gold_evidence_ids']) & {e['clip_id'] for e in row['evidence']}),
                      role=c['role'], shifts=[])
        results.append(record)
        image_data = None
        for shift, cond, order, messages in views(row,c):
            if shift is None:
                cell = record
                cell['calibration_source_indices'] = order
                allowed = label_ids(processor.tokenizer,'ABCD')
            else:
                if not record['shifts'] or shift != record['shifts'][-1]['k']:
                    record['shifts'].append(dict(k=shift, order=order))
                cell = record['shifts'][-1]
                allowed = tokens
            if cond == 'E' and image_data is not None:
                req = dict(prompt=render(processor,messages), multi_modal_data=image_data)
            else:
                req = request_for(processor,messages)
                if cond == 'E':
                    image_data = req.get('multi_modal_data')
            req['prompt'] += 'Answer:'
            requests.append(req)
            settings.append(sampling(max_tokens=1, temperature=0, allowed_token_ids=allowed,
                                     logprobs=len(allowed), seed=c['seed']))
            slots.append((cell, cond, allowed))
            if len(slots) == c['commit_batch_size']:
                flush()
    if slots:
        flush()
    for row,record in zip(rows,results):
        cell = record['shifts'][0]
        scores = cell.get('E',cell['NE'])
        record['prediction'] = chr(65 + max(range(len(scores)), key=scores.__getitem__))
        record['correct'] = record['prediction'] == record['gold_answer']
        if c['dataset']=='D1' and c['variant']=='scores':
            diagnose_disagreement(row,record,c,processor,engine,options)
    return results
