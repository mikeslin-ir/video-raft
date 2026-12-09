"""Explicit single-process training and Gate 0 scoring. GPU entry is lease-guarded by launch.py."""
import math
import runpy
from study import *

def recipes():
    ref = read(PARENT/'configs/B1.json')
    for model in MODELS[1:]:
        save(HERE/'configs'/f'{model}.json', dict(ref,name=model,seed=int(model[-2:])))

def fit(model,mock=False):
    import train_evidence
    if model not in MODELS[1:]:
        raise ValueError(model)
    ref = dict(read(PARENT/'configs/B1.json'),name=model,seed=int(model[-2:]))
    assert read(HERE/'configs'/f'{model}.json')==ref
    if mock:
        train_evidence.run_training(model,smoke_steps=1,mock=True)
        return
    from prepare_inputs import verified_ready
    verified_ready()
    out = HERE/'checkpoints'/model
    signature = dict(recipe=digest(HERE/'configs'/f'{model}.json'),views=digest(INPUT/'views.json'),
                     training_data=str(view_path('train','top8')),validation_data=str(view_path('val','top8')))
    receipt = out/'fit.json'
    if receipt.exists():
        assert read(receipt)==signature
    else:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f'Unidentified training output {out}')
        save(receipt,signature)
    if not (out/'complete.json').exists():
        train_evidence.run_training(model)
        state = read(out/'trainer_state.json')
        best = Path(state['best_model_checkpoint'])
        assert best.parent.resolve()==out and state['epoch']==2
        assert digest(best/'adapter_model.safetensors')==digest(out/'adapter/adapter_model.safetensors')
        assert read(out/'training_config.json')==dict(ORIGINAL,name=model,seed=int(model[-2:]))
        epochs = list(out.glob('checkpoint-*/adapter_model.safetensors'))
        assert len(epochs)==2
        save(out/'complete.json',dict(best=str(best),answer_loss=state['best_metric'],
                                      adapter=digest(out/'adapter/adapter_model.safetensors'),**signature))
    for optimizer in out.glob('checkpoint-*/optimizer.pt'):
        optimizer.unlink()

def fit_receipts():
    for model in MODELS[1:]:
        folder = HERE/'checkpoints'/model
        rec = read(folder/'complete.json')
        assert rec['views']==digest(INPUT/'views.json') and rec['recipe']==digest(HERE/'configs'/f'{model}.json')
        assert rec['adapter']==digest(folder/'adapter/adapter_model.safetensors')

def cells():
    return [(model,split,view) for split,views in VIEWS.items() for model in MODELS for view in views]

def folder(model,split,view):
    return HERE/'runs'/split/model/view

def prediction_path(model,split,view):
    return INPUT/'eval-results'/split/model/view/'predictions.jsonl'

def config(model,split,view):
    if (model,split,view) not in cells():
        raise ValueError((model,split,view))
    src = 'B1-NE/D1' if view=='blind' else 'B1/D4-CG'
    c = read(PARENT/'runs'/src/'run_config.json')
    for k in ('admission','runtime','gpu_uuid','cuda_visible_devices','adapter_sha256','code_sha256'):
        c.pop(k,None)
    p = view_path(split,'top8' if view=='blind' else view)
    adapter = None if model=='base' else str(HERE/'checkpoints'/model/'adapter')
    return dict(c,adapter=adapter,data=str(p),input_sha256=digest(p),variant=model,dataset=split,
                rows=COUNTS[split],role=split,no_evidence=view=='blind',score_letters=True,view=view)

def engine(c):
    if c['adapter']:
        from scoring import score_model
        return score_model(c)
    import vllm
    from data_script.filter_cgbench_vts import VLLMSolver
    assert vllm.__version__=='0.11.2'
    a = SimpleNamespace(**c,revision=None,frame_caps=[c['limit_mm_per_prompt']['image']])
    solver = VLLMSolver(a,enforce_eager=True,logprobs_mode='processed_logprobs')
    return solver.processor,solver.engine,{},dict(solver.runtime,logprobs_mode='processed_logprobs')

def infer_function():
    # Load the original infer function with its original worker.infer_batch binding.
    return runpy.run_path(str(GATE/'gate_worker.py'))['infer']

def validate(rec,row,view):
    order = [] if view=='blind' else [e['clip_id'] for e in row['evidence']]
    assert rec['source_uid']==rec['uid']==row['uid'] and rec['view']==view and rec['video_id']==row['video_id']
    assert rec['gold_answer']==row['answer'] and rec['correct']==(rec['prediction']==row['answer'])
    assert rec['evidence_order']==order and rec['answer_format_valid'] and rec['prediction'] in row['options']
    assert rec['raw_output']=='Answer: '+rec['prediction']
    dist = rec['letter_logprobs']
    assert set(dist)==set(row['options']) and all(math.isfinite(v) for v in dist.values())
    assert abs(sum(map(math.exp,dist.values()))-1)<1e-4 and rec['logp_gold']==dist[row['answer']]

def evaluate(model,split,view):
    from journal import predictions,commit_batch
    from worker import missing_batches
    from utils.data import load_examples
    fit_receipts()
    out = folder(model,split,view)
    c = config(model,split,view)
    if c['adapter']:
        c['adapter_sha256'] = digest(Path(c['adapter'])/'adapter_model.safetensors')
    path = out/'run_config.json'
    if path.exists():
        assert read(path)==c
    else:
        save(path,c)
    group = [dict(r,source_uid=r['uid'],view=view) for r in load_examples(c['data'])]
    expected = {r['uid']:r for r in group}
    assert len(expected)==len(group)==c['rows']
    journal = prediction_path(model,split,view)
    done = predictions(journal,repair=True)
    for uid,rec in done.items():
        validate(rec,expected[uid],view)
    if len(done)<len(group):
        proc,llm,options,runtime = engine(c)
        save(out/'runtime.json',runtime)
        infer = infer_function()
        for batch in missing_batches(group,done,c['commit_batch_size']):
            results = infer(batch,c,proc,llm,options)
            assert len(results)==len(batch)
            for rec,r in zip(results,batch):
                validate(rec,r,view)
            commit_batch(journal,done,results)
    assert done.keys()==expected.keys()
    save(out/'complete.json',dict(rows=len(done),requests=2*len(done),predictions=digest(journal),config=digest(path)))
