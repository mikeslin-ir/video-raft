"""Use the B1 worker journal and V0 grammar, plus a conditional letter score pass."""
import math
import os
from pathlib import Path
import signal
import sys

from gate_jobs import CARDS, job_config, requests
from design import materialize
from study import build, read, request_for
import worker
from options import label_ids

def infer(rows, c, processor, engine, options):
    # worker.infer_batch uses the original V0 grammar for every reward.
    results = worker_v0(rows,c,processor,engine,options)
    if c['score_letters']:
        from vllm import SamplingParams
        batch, tokens, settings = [], [], []
        for r in rows:
            tok = label_ids(processor.tokenizer,sorted(r['options']))
            req = request_for(processor,build(r,c)[0])
            req['prompt'] += 'Answer:'
            batch.append(req)
            tokens.append(tok)
            settings.append(SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=tok,
                                           logprobs=len(tok),seed=c['seed']))
        out = engine.generate(batch,settings,use_tqdm=False,**options)
        if len(out) != len(rows):
            raise ValueError('incomplete letter scores')
        for r,rec,o,ids in zip(rows,results,out,tokens):
            if len(o.prompt_token_ids)+1 > c['max_model_len']:
                raise ValueError('letter score exceeds context')
            step = o.outputs[0].logprobs[0]
            dist = {k:float(step[t].logprob) for k,t in zip(sorted(r['options']),ids)}
            if not all(map(math.isfinite,dist.values())) or abs(sum(map(math.exp,dist.values()))-1)>1e-4:
                raise ValueError('invalid conditional letter distribution')
            rec.update(letter_logprobs=dist,logp_gold=dist[r['answer']])
    for r,rec in zip(rows,results):
        rec.update(source_uid=r['source_uid'],view=r['view'])
    return results

worker_v0 = worker.infer_batch

def execute(out, fd):
    c = read(out/'run_config.json')
    uuid = os.environ.get('SOLVER_INPUT_GPU_UUID')
    if not uuid or CARDS.get(os.environ.get('CUDA_VISIBLE_DEVICES')) != uuid:
        raise RuntimeError('Expected an admitted GPU 2 or 3')
    expected = job_config((c['variant'],c['dataset']))
    if any(c.get(k)!=v for k,v in expected.items() if k!='gpu_memory_utilization'):
        raise ValueError('Assigned job inputs changed')
    worker.dataset = lambda _: [materialize(s) for s in requests(c['variant'])]
    worker.infer_batch = infer
    if c['score_letters']:
        from scoring import score_model
        worker.load_model = score_model
    worker.execute(out,fd)

if __name__=='__main__':
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    execute(Path(sys.argv[1]),int(sys.argv[2]))
