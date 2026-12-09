"""One engine per model per worker. Atomic cell publication and batch-level restart."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import math
import sqlite3
from paths import *
from render import Renderer, CFG
from vendor.common import build, render
from vendor.letters import ConditionalLetters

def solver_config(model):
    c = read(NB/'runs/test'/model/'top8/run_config.json')
    if c['adapter']:
        assert sha(Path(c['adapter'])/'adapter_model.safetensors')==CFG['adapter_sha256']
    return dict(c,gpu_memory_utilization=.8)

class Engine(ConditionalLetters):
    def __init__(self,model,mode):
        from admission_gate import require_worker
        from vendor.solver import engine
        self.cfg = solver_config(model)
        require_worker()
        self.proc,self.engine,self.options,self.runtime = engine(
            self.cfg, 'raw_logprobs' if mode=='one_pass' else 'processed_logprobs',
            CFG['raw_top_n'] if mode=='one_pass' else 20)

    def grammar(self,rows):
        from vendor.grammar import infer_batch
        records = infer_batch(rows,self.cfg,self.proc,self.engine,self.options)
        assert all(v['answer_format_valid'] and v['raw_output']=='Answer: '+v['prediction'] for v in records)
        return [v['prediction'] for v in records]

    def one_pass(self,rows):
        from vendor.grammar import infer_batch
        assert self.runtime['logprobs_mode']=='raw_logprobs' and self.cfg['constrained_decoding']
        def extract(row,result):
            return raw_letters(self.proc.tokenizer,row,result)
        records = infer_batch(rows,self.cfg,self.proc,self.engine,self.options,CFG['raw_top_n'],extract)
        assert all(r['answer_format_valid'] and r['raw_output']=='Answer: '+r['prediction'] for r in records)
        return [r['prediction'] for r in records], [r['letter_logprobs'] for r in records]


class MaskedLogprobsError(RuntimeError):
    pass


def raw_letters(tokenizer,row,result):
    """Find the step that completed the answer, allowing a split-off space and trailing EOS."""
    ids = list(result.token_ids)
    options = sorted(row['options'])
    answers = ['Answer: '+label for label in options]
    if result.text not in answers or len(ids)!=len(result.logprobs):
        raise ValueError(f"Invalid grammar output or logprob alignment for {row['uid']}")
    for i in range(len(ids)):
        if tokenizer.decode(ids[:i+1]) == result.text:
            break
    else:
        raise ValueError(f"Cannot locate answer letter for {row['uid']}")
    prefix = tokenizer.decode(ids[:i])
    step = result.logprobs[i]
    values = {}
    for label,answer in zip(options,answers):
        tail = tokenizer.encode(answer[len(prefix):],add_special_tokens=False)
        if not answer.startswith(prefix) or len(tail)!=1 or tokenizer.decode(ids[:i]+tail)!=answer:
            raise ValueError(f"{row['uid']}: {label} is not one token at the generated letter position")
        token, = tail
        if token not in step or not math.isfinite(step[token].logprob):
            raise ValueError(f"{row['uid']}: missing finite logprob for {label} at step {i}; increase raw_top_n")
        if answer==result.text and token!=ids[i]:
            raise ValueError(f"{row['uid']}: generated and scored token IDs differ")
        values[label] = float(step[token].logprob)
    # A finite grammar-forbidden continuation demonstrates that this step is pre-mask.
    for token,entry in step.items():
        if math.isfinite(entry.logprob):
            continuation = tokenizer.decode(ids[:i]+[token])
            if not any(answer.startswith(continuation) for answer in answers):
                break
    else:
        raise MaskedLogprobsError(f"{row['uid']}: top-N has no finite grammar-forbidden continuation; "
                                  "pre-mask logprobs unavailable or unverified")
    peak = max(values.values())
    z = peak + math.log(sum(math.exp(value-peak) for value in values.values()))
    return {label:value-z for label,value in values.items()}

class Fake:
    def __init__(self):
        self.calls = dict(grammar=0,letters=0,one_pass=0)
        self.cfg = read(NB/'runs/test/nb-s42/top8/run_config.json')

    def digest(self,r):
        # Walk the real prompt builder, including JPEG existence and display order.
        msg,ids,_ = build(r,self.cfg)
        assert ids==[e['clip_id'] for e in r['evidence']]
        return hashlib.sha256(json.dumps(msg,ensure_ascii=False).encode()).digest()

    def grammar(self,rows):
        self.calls['grammar'] += len(rows)
        return [sorted(r['options'])[self.digest(r)[-1]%len(r['options'])] for r in rows]

    def letters(self,rows):
        self.calls['letters'] += len(rows)
        return [self.distribution(r) for r in rows]

    def distribution(self,r):
        logits = dict(zip(sorted(r['options']),(n/64 for n in self.digest(r))))
        z = math.log(sum(math.exp(v) for v in logits.values()))
        return {k:v-z for k,v in logits.items()}

    def one_pass(self,rows):
        self.calls['one_pass'] += len(rows)
        dists = [self.distribution(r) for r in rows]
        return [max(d,key=d.get) for d in dists], dists

def score(engine,rows,renderer,mode):
    if mode=='one_pass':
        chosen,dists = engine.one_pass(rows)
    elif mode in ('letter_only','two_pass'):
        grammar = engine.grammar(rows) if mode=='two_pass' else None
        dists = engine.letters(rows)
        chosen = grammar if grammar is not None else [max(d,key=d.get) for d in dists]
    else:
        raise ValueError(mode)
    for r,pred,d in zip(rows,chosen,dists,strict=True):
        ids = [e['clip_id'] for e in r['evidence']]
        gold = renderer.gold_ids(r['uid'])
        assert pred in r['options'] and d.keys()==r['options'].keys() and abs(sum(map(math.exp,d.values()))-1)<1e-4
        yield dict(uid=r['uid'],video_id=r['video_id'],prediction=pred,gold_answer=r['answer'],
                   correct=pred==r['answer'],logp_gold=d[r['answer']],letter_logprobs=d,
                   clips=ids,frame_paths=[e['frame_paths'] for e in r['evidence']],
                   gold_hit=bool(gold.intersection(ids)) if gold is not None else None)

@lru_cache(None)
def signature(bench,fake):
    from candidates import CG_FEATURES, PREP
    from render import lv_db
    files = sorted(CODE.glob('*.py')) + [CODE/'config.json', CODE/'sources.json']
    files += [p for p in sorted((CODE/'vendor').rglob('*')) if p.is_file() and p.suffix in ('.py','.json')]
    files += ([CG_FEATURES,SPLIT/'inputs/test-top8.jsonl',SPLIT/'inputs/test-gold-V0.jsonl',SPLIT/'inputs/test-top32.jsonl',
               F_DIR/'siglip/features/test.sqlite',CODE.parent/'cgbench/simple_frames/evidence_pool.jsonl'] if bench=='cg' else
              [PREP,D4,D2]+([] if fake else [lv_db(i).with_suffix('.json') for i in range(2)]))
    return hashlib.sha256(json.dumps([(str(p),sha(p)) for p in files]).encode()).hexdigest()

def folder(root,mode,cell):
    return root/mode/cell.name

def run_cell(root,cell,renderer,load_engine,mode,fixture=False):
    out = folder(root,mode,cell)
    out.mkdir(parents=True,exist_ok=True)
    uids = list(renderer.rows)
    if fixture:
        uids = uids[:8]
    identity = dict(cell=asdict(cell),scoring_mode=mode,fixture=fixture,
                    signature=signature(cell.bench,fixture),count=len(uids))
    config,journal,result,receipt = [out/name for name in ('identity.json','journal.sqlite','predictions.jsonl','complete.json')]
    if config.exists():
        assert read(config)==identity
    else:
        assert not any(out.iterdir())
        save(config,identity)
    if receipt.exists():
        assert read(receipt)==dict(identity=sha(config),predictions=sha(result),n=len(uids))
        return
    from contextlib import closing
    with closing(sqlite3.connect(output(journal))) as db:
        db.execute('CREATE TABLE IF NOT EXISTS predictions(uid TEXT PRIMARY KEY,row TEXT NOT NULL)')
        have = {u for u, in db.execute('SELECT uid FROM predictions')}
        assert have<=set(uids)
        missing = [u for u in uids if u not in have]
        for i in range(0,len(missing),4):
            group = [renderer.row(u,cell) for u in missing[i:i+4]]
            records = list(score(load_engine(cell.model),group,renderer,mode))
            with db:
                db.executemany('INSERT INTO predictions VALUES (?,?)',[(r['uid'],json.dumps(r,allow_nan=False)) for r in records])
        committed = dict(db.execute('SELECT uid,row FROM predictions'))
        assert committed.keys()==set(uids)
        with atomic(result) as tmp, tmp.open('w') as stream:
            for u in uids:
                stream.write(committed[u]+'\n')
    save(receipt,dict(identity=sha(config),predictions=sha(result),n=len(uids)))
    journal.unlink()
