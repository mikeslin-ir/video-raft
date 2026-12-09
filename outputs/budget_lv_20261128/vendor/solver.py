import math
from types import SimpleNamespace

def engine(c, logprobs_mode="processed_logprobs", max_logprobs=20):
    if c['adapter']:
        from scoring import score_model
        return score_model(c, logprobs_mode, max_logprobs)
    import vllm
    from data_script.filter_cgbench_vts import VLLMSolver
    assert vllm.__version__=='0.11.2'
    a = SimpleNamespace(**c,revision=None,frame_caps=[c['limit_mm_per_prompt']['image']])
    solver = VLLMSolver(a,enforce_eager=True,logprobs_mode=logprobs_mode, max_logprobs=max_logprobs)
    return solver.processor,solver.engine,{},dict(solver.runtime,logprobs_mode=logprobs_mode, max_logprobs=max_logprobs)


def validate(rec,row,view):
    order = [] if view=='blind' else [e['clip_id'] for e in row['evidence']]
    assert rec['source_uid']==rec['uid']==row['uid'] and rec['view']==view and rec['video_id']==row['video_id']
    assert rec['gold_answer']==row['answer'] and rec['correct']==(rec['prediction']==row['answer'])
    assert rec['evidence_order']==order and rec['answer_format_valid'] and rec['prediction'] in row['options']
    assert rec['raw_output']=='Answer: '+rec['prediction']
    dist = rec['letter_logprobs']
    assert set(dist)==set(row['options']) and all(math.isfinite(v) for v in dist.values())
    assert abs(sum(map(math.exp,dist.values()))-1)<1e-4 and rec['logp_gold']==dist[row['answer']]
