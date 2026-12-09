"""Baseline vLLM engine and evaluation, with the selector32 letters-only reward channel."""
import hashlib
import json
import math
import sqlite3

from binding import baseline, baseline_jobs, digest


class Solver:
    def __init__(self, cache, *, adapter=None):
        self.cfg = baseline_jobs.config('nb-s42','val','top8')
        if adapter is not None:
            self.cfg['adapter'] = str(adapter)
        self.cfg['gpu_memory_utilization'] = 0.80
        self.proc,self.engine,self.options,self.runtime = baseline_jobs.engine(self.cfg)
        assert self.runtime['vllm'] == '0.11.2' and self.cfg['image_max_pixels'] == 131072
        self.infer = baseline_jobs.infer_function()
        self.sha = digest(baseline.Path(self.cfg['adapter'])/'adapter_model.safetensors')
        self.db = sqlite3.connect(cache,timeout=120)
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, gold_logp REAL NOT NULL)')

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
            result.append(dist[r['answer']])
        return result

    def rewards(self, rows):
        keys,missing,values = [],{},{}
        for r in rows:
            # Includes clip order, exact selected paths, captions, original option order,
            # target letter and adapter identity. Ordered draws of the same set share a prompt.
            identity = [self.sha, r['uid'],r['question'],r['options'],r['answer'],r['evidence']]
            key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            keys.append(key)
            item = self.db.execute('SELECT gold_logp FROM scores WHERE key=?',(key,)).fetchone()
            if item is None:
                missing[key] = r
            else:
                values[key] = item[0]
        items = list(missing.items())
        for start in range(0,len(items),self.cfg['batch_size']):
            batch = items[start:start+self.cfg['batch_size']]
            scores = self.letters([r for _,r in batch])
            with self.db:
                for (key,_),v in zip(batch,scores,strict=True):
                    self.db.execute('INSERT OR IGNORE INTO scores VALUES (?,?)',(key,v))
                    values[key], = self.db.execute('SELECT gold_logp FROM scores WHERE key=?',(key,)).fetchone()
        return [values[k] for k in keys]

    def evaluate(self, rows):
        result = self.infer(rows,self.cfg,self.proc,self.engine,self.options)
        for rec,row in zip(result,rows,strict=True):
            baseline_jobs.validate(rec,row,row['view'])
        return result


class PairedSolver:
    """A single policy step waits for both halves and preserves rollout order."""
    def __init__(self, local, connection):
        self.local = local
        self.connection = connection
        self.sha = local.sha
        if connection.recv() != self.sha:
            raise RuntimeError('The two solvers loaded different adapters')

    def batch(self, method, rows):
        cut = (len(rows)+1)//2
        if cut == len(rows):
            return getattr(self.local,method)(rows)
        self.connection.send((method,rows[cut:]))
        local = getattr(self.local,method)(rows[:cut])
        remote = self.connection.recv()
        if len(local) != cut or len(remote) != len(rows)-cut:
            raise RuntimeError('Incomplete paired solver response')
        return local + remote

    def rewards(self, rows):
        return self.batch('rewards',rows)

    def evaluate(self, rows):
        return self.batch('evaluate',rows)


def serve(solver, connection):
    connection.send(solver.sha)
    while True:
        try:
            method, rows = connection.recv()
        except EOFError:
            return
        if method not in ('rewards','evaluate'):
            raise ValueError(method)
        connection.send(getattr(solver,method)(rows))
