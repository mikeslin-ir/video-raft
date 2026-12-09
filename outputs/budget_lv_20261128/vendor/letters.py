import math
from vendor import common as baseline

class ConditionalLetters:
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


