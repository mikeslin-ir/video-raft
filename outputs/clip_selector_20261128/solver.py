"""One admitted, frozen nb-s42 solver engine per worker."""
import math
from binding import baseline, baseline_jobs
from envstudy import BASE, read, sha


class Solver:
    def __init__(self):
        self.cfg = baseline_jobs.config('nb-s42','test','top8')
        self.cfg['gpu_memory_utilization'] = .8
        self.sha = sha(BASE/'checkpoints/nb-s42/adapter/adapter_model.safetensors')
        if self.sha != read(BASE/'checkpoints/nb-s42/complete.json')['adapter']:
            raise ValueError('Changed nb-s42 checkpoint')
        from devices import before_load
        before_load()
        self.proc,self.engine,self.options,self.runtime = baseline_jobs.engine(self.cfg)

    def letters(self, rows):
        from options import label_ids
        from vllm import SamplingParams
        requests,params,ids = [],[],[]
        for r in rows:
            msg,order,_ = baseline.build(r,self.cfg)
            assert order == [e['clip_id'] for e in r['evidence']]
            req = baseline.request_for(self.proc,msg)
            req['prompt'] += 'Answer:'
            tok = label_ids(self.proc.tokenizer,sorted(r['options']))
            requests.append(req)
            ids.append(tok)
            params.append(SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=tok,
                                         logprobs=len(tok),seed=self.cfg['seed']))
        outputs = self.engine.generate(requests,params,use_tqdm=False,**self.options)
        result = []
        for r,tok,o in zip(rows,ids,outputs,strict=True):
            assert len(o.prompt_token_ids)+1 <= self.cfg['max_model_len']
            step = o.outputs[0].logprobs[0]
            dist = {k:float(step[t].logprob) for k,t in zip(sorted(r['options']),tok)}
            assert all(map(math.isfinite,dist.values())) and abs(sum(map(math.exp,dist.values()))-1)<1e-4
            result.append(dist)
        return result


    def batch(self, mode, rows):
        if mode=='letters':
            return self.letters(rows)
        if mode not in ('eval','control','grammar'):
            raise ValueError(mode)
        from worker import infer_batch
        records = infer_batch(rows,self.cfg,self.proc,self.engine,self.options)
        if mode=='grammar':
            return [dict(prediction=r['prediction']) for r in records]
        if mode=='control':
            from control import control_inputs
            for row,rec in zip(rows,records,strict=True):
                rec['inputs'] = control_inputs(row,self.cfg,self.proc)
        dists = self.letters(rows)
        for r,rec,d in zip(rows,records,dists,strict=True):
            rec.update(source_uid=r['source_uid'],view=r['view'],letter_logprobs=d,logp_gold=d[r['answer']])
            baseline_jobs.validate(rec,r,r['view'])
        return records
