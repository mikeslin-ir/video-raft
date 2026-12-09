"""Render from original JPEGs at a frozen per-frame grid."""
from functools import lru_cache
from PIL import Image
from shared import read, CFG, require, shifts
from hf import encode
from schedule import image_tokens
from stage0_vendor import common
from stage0_vendor.rotation import shifted
from stage0_vendor.utils.frame_inference import saved_frame_timestamps
from stage0_vendor.utils.prompting import simple_question_header
from qwen_vl_utils.vision_process import smart_resize, to_rgb

DENSITIES = {'control': (6,131072), 'frames': (24,131072),
             'mixed': (12,262144), 'pixels': (6,524288)}
ARMS = [s+'-'+d for s in ('R','G') for d in DENSITIES] + ['R8']

@lru_cache(None)
def original(path):
    with Image.open(path) as im:
        return im.size

@lru_cache(None)
def grid(width, height, cap):
    h,w = smart_resize(height,width,32,4096,cap)
    dims = min(w,width//32*32), min(h,height//32*32)
    require(min(dims) >= 32, 'Native JPEG too small for a merged token')
    return dims

def sample(lengths, count, spill):
    counts = [min(n,count) for n in lengths]
    if spill:
        for j,n in enumerate(lengths):
            counts[j] += min(n-counts[j], count*len(counts)-sum(counts))
    return [[i*(n-1)//(m-1) if m>1 else 0 for i in range(m)] for n,m in zip(lengths,counts)]

def tokens(grids):
    return sum(w*h//1024 for w,h in grids)

def allocate(paths, counts, cap, ceiling):
    dims = [original(p) for p in paths]
    def grids(step):
        return [grid(w,h,step*1024) for w,h in dims]
    high = cap//1024
    result = grids(high)
    if tokens(result) <= ceiling:
        return result
    low = 4
    require(tokens(grids(low)) <= ceiling, 'R8 budget below minimum')
    while high-low > 1:
        mid = (low+high)//2
        if tokens(grids(mid)) <= ceiling:
            low = mid
        else:
            high = mid
    result, larger = grids(low), grids(high)
    # Bit-reversed time indices spread upgrades over the clip, alternating clips at each index.
    order = sorted((int(f'{i:05b}'[::-1],2), j, sum(counts[:j])+i)
                   for j,n in enumerate(counts) for i in range(n))
    total = tokens(result)
    for _,_,index in order:
        delta = tokens([larger[index]]) - tokens([result[index]])
        if total+delta <= ceiling:
            result[index] = larger[index]
            total += delta
    return result

def make_view(clips, ids, density, ceiling=None):
    count, cap = DENSITIES[density]
    indices = sample([len(clips[c]['frame_files']) for c in ids], count, density in ('frames','mixed'))
    paths = [clips[c]['frame_files'][i] for c,idx in zip(ids,indices) for i in idx]
    if ceiling is None:
        ceiling = sum(image_tokens(p,cap) for p in paths)
    counts = list(map(len,indices))
    grids = allocate(paths, counts, cap, ceiling)
    return dict(clips=ids,indices=indices,counts=counts,grids=list(map(list,grids)),visual_tokens=tokens(grids))

def evidence(plan, u, arm):
    item = plan['questions'][u]
    view = item['views'][arm]
    result = []
    for pos,(cid,idx) in enumerate(zip(view['clips'],view['indices']),1):
        clip = plan['clips'][cid]
        paths = [clip['frame_files'][i] for i in idx]
        fields = {k:v for k,v in clip.items() if k != 'frame_files'}
        ev = dict(fields, round=1,round_rank=pos,evidence_id=f'E{pos}',filtered_info='',frame_paths=paths)
        ev['frame_timestamps'] = saved_frame_timestamps(ev)
        result.append(ev)
    return dict(item['row'],evidence=result)

def prompts(proc, row):
    cfg = read(CFG)
    msg = common.build(row,cfg)[0]
    for k in shifts(len(row['options'])):
        msg[-1]['content'][0]['text'] = simple_question_header(shifted(row,k))
        yield k,common.render(proc,msg)+'Answer:'

def path_grids(row,view):
    paths = [p for clip in row['evidence'] for p in clip['frame_paths']]
    return list(zip(paths,map(tuple,view['grids']),strict=True))

def pixels(path,dims):
    with Image.open(path) as im:
        return to_rgb(im).resize(dims)

def request(text, row, view):
    return dict(prompt=text,multi_modal_data={'image':[pixels(p,wh) for p,wh in path_grids(row,view)]})

def verified_batch(proc, req, view, expected, device):
    batch = encode(proc,req,device)
    grid = batch['image_grid_thw'].tolist()
    merge = proc.image_processor.merge_size
    patch = proc.image_processor.patch_size
    require(grid == [[1,h//patch,w//patch] for w,h in view['grids']], 'Per-image processor grid drift')
    require(sum(t*h*w//merge**2 for t,h,w in grid) == view['visual_tokens'], 'Visual tokens drift')
    require(batch['input_ids'].shape[1] == expected, 'Sequence length drift')
    return batch
