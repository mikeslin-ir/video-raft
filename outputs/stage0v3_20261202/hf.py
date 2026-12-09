"""Shifted HF inputs, conditional-letter scoring, and a narrow adapter to upstream CLEAR."""
from pathlib import Path
import sys
from unittest.mock import patch
from protocol import CODE, RULES, HIGH, require, object_hash
from pilot_common import signature, sha_bytes
from pilot_requests import solver_request
from stage0_vendor import common
from stage0_vendor.options import rotation
from stage0_vendor.rotation import shifted

def request(proc,row,k,cfg,arm):
    if arm in ('BLIND','question'):
        require(not row['evidence'], 'Text-only request received clips')
        msg, _, _ = common.build(shifted(row,k),cfg)
        instruction = 'Answer the multiple-choice video question using the candidate evidence.'
        heading = '\n\nCandidate Evidence:\n'
        block, = msg[-1]['content']
        require(msg[0]['content'].startswith(instruction) and block['text'].endswith(heading),
                'Unexpected pilot prompt format')
        msg[0]['content'] = 'Answer the multiple-choice question.' + msg[0]['content'].removeprefix(instruction)
        block['text'] = block['text'].removesuffix(heading)
        return dict(prompt=common.render(proc,msg)+'Answer:')
    if arm not in HIGH:
        return solver_request(proc,row,k,cfg)
    native = solver_request(proc,row,k,dict(cfg,image_max_pixels=2*cfg['image_max_pixels']))
    if arm == HIGH[1]:
        from PIL import Image
        low = solver_request(proc,row,k,cfg)
        require(native['prompt'] == low['prompt'], 'Resolution changed text')
        native['multi_modal_data']['image'] = [a.resize(b.size,Image.Resampling.BICUBIC)
            for a,b in zip(low['multi_modal_data']['image'],native['multi_modal_data']['image'],strict=True)]
    return native

def fingerprint(req,ids):
    if req.get('multi_modal_data'):
        fp = signature(req)
    else:
        fp = dict(prompt=sha_bytes(req['prompt'].encode()),images=[])
    return object_hash(dict(**fp,label_ids=ids))

def encode(proc,req,device):
    images = req.get('multi_modal_data',{}).get('image')
    return proc(text=[req['prompt']],images=images,do_resize=False,return_tensors='pt',
                truncation=False).to(device)

def probabilities(model,batch,ids):
    import torch
    logits = model(**batch,logits_to_keep=1,use_cache=False).logits[0,-1,ids]
    return torch.log_softmax(logits.float(),dim=-1).tolist()

def align(values,k):
    aligned = [None]*len(values)
    for j,x in zip(rotation(len(values),k),values,strict=True):
        aligned[j] = x
    return aligned

def positions(proc,msg,req,batch,clips):
    """Map literal query spans and each original JPEG to the actual expanded HF input."""
    prompt = req['prompt']
    header = msg[-1]['content'][0]['text'].split('\n\nCandidate Evidence:\n')[0]
    # Replay this text after the FULL prefix only for attention. In the pilot
    # layout the original question/options cannot causally attend to any image.
    query_text = '\n'+header+'\n'+msg[0]['content']
    query_ids = proc.tokenizer.encode(query_text,add_special_tokens=False)
    tokens = proc.tokenizer(prompt)
    actual = batch['input_ids'][0].tolist()
    grids = batch['image_grid_thw'].tolist()
    merge = proc.image_processor.merge_size
    image_id = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
    cursor, frames = 0, []
    for token in tokens.input_ids:
        if token == image_id:
            t,h,w = grids[len(frames)]
            count = t*h*w//merge**2
            require(actual[cursor:cursor+count]==[image_id]*count,'Unexpected visual token expansion')
            frames.append(list(range(cursor,cursor+count)))
            cursor += count
        else:
            require(actual[cursor]==token, 'Unmapped text token')
            cursor += 1
    groups, f = [], 0
    for c in clips:
        n = len(c['frame_paths'])
        groups.append([j for frame in frames[f:f+n] for j in frame])
        f += n
    require(cursor==len(actual) and f==len(grids)==len(frames) and len(groups)==8
            and all(groups) and query_ids, 'Incomplete CLEAR token mapping')
    return query_ids,groups

# Import just the authors' two standalone modules; no package install or video decoding.
UPSTREAM = CODE/'third_party/CLEAR/src/clear_video'
def clear_kernels():
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0,str(UPSTREAM))
    import attention, core
    require(all(UPSTREAM == Path(m.__file__).resolve().parent for m in (attention,core)), 'CLEAR module collision')
    return attention, core

def continuation_scores(query,key,query_positions,clip_positions,scaling,mask,causal=True):
    """CLEAR selected_attention_scores with cache-relative Q rows and absolute K columns.

    This is the authors' per-head, per-query-chunk normalized post-RoPE calculation.
    Only the small question continuation has new Q rows. SDPA supplies its actual mask.
    """
    import torch
    heads,qlen,width = query.shape[1:]
    klen = key.shape[-2]
    require(causal and query.shape[0]==1 and heads%key.shape[1]==0 and klen>qlen,'Invalid replay Q/K')
    require(query_positions==list(range(qlen)),'Replay must contain only query tokens')
    device = query.device
    rows = torch.arange(qlen,device=device)
    columns = torch.arange(klen,device=device)
    groups = [torch.tensor(c,device=device) for c in clip_positions]
    scores = torch.zeros(len(groups),device=device,dtype=torch.float32)
    for head in range(heads):
        kh = key[0,head//(heads//key.shape[1])].float()
        for chunk in rows.split(32):
            logits = query[0,head,chunk].float() @ kh.T * (width**-.5 if scaling is None else scaling)
            logits.masked_fill_(columns[None,:] > (chunk+klen-qlen)[:,None],-torch.inf)
            if mask is not None:
                require(mask.ndim==4,'Unexpected SDPA mask')
                m = mask[0,0 if mask.shape[1]==1 else head].expand(qlen,klen)[chunk]
                if m.dtype==torch.bool:
                    logits.masked_fill_(~m,-torch.inf)
                else:
                    logits += m.float()
            probs = logits.softmax(-1)
            for i,indices in enumerate(groups):
                scores[i] += probs[:,indices].sum()/len(indices)
    return scores/(heads*qlen)

def clear_score(model,proc,cfg,row,k,ids,req,batch,off):
    import torch
    attention,core = clear_kernels()
    layers = model.get_base_model().model.language_model.layers
    selected = RULES['clear']['layers']
    require(len(layers)==36,'Unexpected decoder depth')
    msg = common.build(shifted(row,k),cfg)[0]
    ev = sorted(row['evidence'],key=lambda c:(c['round'],c['round_rank']))
    query,groups = positions(proc,msg,req,batch,ev)
    device = batch['input_ids'].device
    memory = {}
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
        memory['before_full_bytes'] = torch.cuda.memory_allocated(device)
    original = continuation_scores
    def measured(*args,**kwargs):
        if device.type != 'cuda':
            return original(*args,**kwargs)
        memory['full_and_replay_peak_bytes'] = torch.cuda.max_memory_allocated(device)
        memory['pre_capture_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.memory_allocated(device)
        result = original(*args,**kwargs)
        memory.update(baseline_bytes=start,peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      capture_extra_bytes=torch.cuda.max_memory_allocated(device)-start,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        return result
    length = batch['input_ids'].shape[1]
    # Cache the unchanged FULL prefix. The continuation is attention-only and
    # never supplies a residual, label score or decision hidden state.
    with core.capture_states(layers,selected,length-1) as full:
        output = model(**batch,logits_to_keep=1,use_cache=True)
    unsteered = torch.log_softmax(output.logits[0,-1,ids].float(),dim=-1).tolist()
    cache = output.past_key_values
    require(cache.get_seq_length()==length,'Incomplete FULL prefill cache')
    del output
    q = torch.tensor([query],device=device)
    suffix_rows = list(range(len(query)))
    with patch.object(attention,'selected_attention_scores',measured):
        with attention.capture_hf_attention(layers[-1].self_attn,suffix_rows,groups) as captured:
            model(input_ids=q,past_key_values=cache,cache_position=torch.arange(length,length+len(query),device=device),
                  attention_mask=torch.ones((1,length+len(query)),dtype=batch['attention_mask'].dtype,device=device),
                  logits_to_keep=1,use_cache=True)
    del cache
    chosen = core.select_clips(captured['scores'],4)
    probes, probe_keys = {}, {}
    for name,clips in [('question',[]),('salient',[ev[i] for i in chosen])]:
        preq = request(proc,dict(row,evidence=clips),k,cfg,name)
        probe_keys[name] = fingerprint(preq,ids)
        pb = encode(proc,preq,device)
        require(pb['input_ids'][0,-1].item()==batch['input_ids'][0,-1].item(), 'Decision token changed')
        with core.capture_states(layers,selected,pb['input_ids'].shape[1]-1) as states:
            result = probabilities(model,pb,ids)
        probes[name] = states
        if name=='salient':
            salient = result
        del pb
    deltas, gates = {}, {}
    for layer in selected:
        deltas[layer],gates[layer] = core.residual_update(full[layer],{n:s[layer] for n,s in probes.items()},
            0 if off else RULES['clear']['alpha'], RULES['clear']['threshold'])
    with core.inject_states(layers,deltas,length-1,length):
        values = probabilities(model,batch,ids)
    if device.type=='cuda':
        # The capture callback resets counters once to isolate its scratch use.
        memory['arm_peak_allocated_bytes'] = max(memory['full_and_replay_peak_bytes'],
                                                 torch.cuda.max_memory_allocated(device))
        memory['arm_peak_reserved_bytes'] = max(memory['pre_capture_peak_reserved_bytes'],
                                                torch.cuda.max_memory_reserved(device))
    return values,dict(salient_aligned=align(salient,k),salient_prediction_index=align(salient,k).index(max(salient)),
                       probe_requests=probe_keys,unsteered_aligned=align(unsteered,k),
                       selected_indices=[i+1 for i in chosen],attention=captured['scores'].tolist(),
                       gates=gates,attention_memory=memory,query_rows=len(query),
                       query_rows_after_evidence=len(query), attention_query_token_hash=object_hash(query))

def parity(x,y):
    delta = max(abs(a-b) for a,b in zip(x,y,strict=True))
    return dict(max_abs=delta,agree=x.index(max(x))==y.index(max(y)))
