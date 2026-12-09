"""Coordinator-owned, transactional score cache and batched solver interface."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import sqlite3

from frames import FrameStage, Renderer


class Scores:
    def __init__(self, out, engine, stage):
        self.engine = engine
        self.stage = stage
        self.counts = Counter()
        self.db = sqlite3.connect(out/'scores.sqlite',timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (k TEXT PRIMARY KEY,v TEXT NOT NULL)')

    @lru_cache(maxsize=3)
    def renderer(self, split):
        return Renderer(split)

    def fetch(self, requests, mode='letters', bypass=False, swap_workers=False):
        keys, pending, values = [],{},{}
        for r in requests:
            key = json.dumps([mode,r.uid,r.order,sorted(r.clips),self.stage.fingerprint(r.split),self.engine.sha])
            keys.append(key)
            if key in pending or key in values:
                continue
            hit = None if bypass else self.db.execute('SELECT v FROM scores WHERE k=?',(key,)).fetchone()
            if hit:
                values[key] = json.loads(hit[0])
            else:
                pending[key] = r
        items = list(pending.items())
        for start in range(0,len(items),8):
            batch = items[start:start+8]
            rows = [self.renderer(r.split).row(r.uid,r.clips,self.stage,r.order) for _,r in batch]
            results = self.engine.batch(mode,rows,swap_workers=swap_workers)
            with self.db:
                for (key,r),v in zip(batch,results,strict=True):
                    values[key] = v
                    if not bypass:
                        self.db.execute('INSERT INTO scores VALUES (?,?)',(key,json.dumps(v,allow_nan=False)))
        self.counts.update(requests=len(keys),misses=len(pending))
        return [values[k] for k in keys]


@lru_cache(None)
def fake_control_config():
    from binding import baseline_jobs
    return baseline_jobs.config('nb-s42','test','top8')


class Fake:
    sha = 'fake-sha-fixture'

    def batch(self, mode, rows, swap_workers=False):
        results = []
        for row in rows:
            raw = json.dumps([row['options'],row['evidence']],sort_keys=True).encode()
            labels = sorted(row['options'])
            logits = hashlib.sha256(raw).digest()[:len(labels)]
            norm = sum(math.exp(a/64) for a in logits)
            dist = {k:a/64-math.log(norm) for k,a in zip(labels,logits)}
            pred = max(dist,key=dist.get)
            if mode=='letters':
                results.append(dist)
                continue
            # Distinct grammar channel so the validation fixture exercises both decisions.
            value = dict(prediction=labels[(labels.index(pred)+1)%len(labels)],logp_gold=dist[row['answer']])
            if mode=='control':
                from control import control_inputs, processor
                cfg = fake_control_config()
                value['uid'] = row['uid']
                value['inputs'] = control_inputs(row,cfg,processor(cfg['model']))
            results.append(value)
        return results
