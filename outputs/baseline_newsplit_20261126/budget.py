"""Exact CPU prompt census for both passes, with the requested token-scaled timing model."""
from functools import lru_cache
from jobs import *

@lru_cache(maxsize=None)
def visual(path):
    from PIL import Image
    from qwen_vl_utils.vision_process import smart_resize
    with Image.open(path) as im:
        w,h = im.size
    h,w = smart_resize(h,w,32,min_pixels=4096,max_pixels=131072)
    return h*w//1024

def counts(proc,row,c):
    msg = build(row,c)[0]
    prompt = render(proc,msg)
    imgs = [part['image'] for part in msg[1]['content'] if part['type']=='image']
    extra = sum(visual(p)-1 for p in imgs)
    lengths = []
    for suffix in ('','Answer:'):
        ids = proc.tokenizer.encode(prompt+suffix,add_special_tokens=False)
        assert ids.count(proc.image_token_id)==len(imgs)
        lengths.append(len(ids)+extra)
    assert lengths[0]<=c['max_input_tokens'] and lengths[1]+1<=c['max_model_len']
    return lengths

def main():
    from transformers import AutoProcessor
    cpu_only()
    processor = AutoProcessor.from_pretrained(ORIGINAL['model'],local_files_only=True)
    costs = {}
    for s,views in VIEWS.items():
        for v in views:
            c = config('base',s,v)
            lengths = [counts(processor,r,c) for r in rows(c['data'])]
            total = sum(map(sum,lengths))
            requests = 2*len(lengths)
            costs[s+'/'+v] = dict(questions=len(lengths),requests=requests,mean_tokens=total/requests,
                                   max_tokens=max(map(max,lengths)),gpu_h=2.08*total/2500/3600)
            print(s,v,costs[s+'/'+v],flush=True)
    training = 2*COUNTS['train']
    validation = 3*COUNTS['val']  # epoch 1, epoch 2, and final best-adapter evaluate()
    fit = (7.8*training+validation/.34)/3600
    inv = read(HERE/'inventory.json')
    emb = (60+(inv['missing_queries']+inv['missing_docs'])/8)/3600 if inv['missing_queries'] or inv['missing_docs'] else 0
    eval_h = sum(v['gpu_h'] for v in costs.values())*len(MODELS)
    result = dict(per_model=costs,eval_requests=sum(v['requests'] for v in costs.values())*len(MODELS),
                  eval_gpu_h=eval_h,fit_examples_per_seed=training,validation_examples_per_seed=validation,
                  fit_gpu_h_per_seed=fit,estimated_embed_gpu_h=emb,total_gpu_h=emb+2*fit+eval_h)
    save(HERE/'budget.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
