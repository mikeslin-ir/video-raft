"""Deterministic video shards with frame checksums and atomic publication."""
from collections import defaultdict
from functools import lru_cache
import json
import math
import time
import numpy as np
import torch
from paths_b import *
from inventory import paths

ROOT=ART/'regions'

def partition(catalog):
    videos=defaultdict(list)
    for cid,c in sorted(catalog.items()):
        videos[c['video_id']].append(cid)
    return videos

def offsets(cids,catalog):
    out={}
    cursor=0
    for cid in cids:
        n=catalog[cid]['count']
        out[cid]=[cursor,cursor+n]
        cursor+=n
    return out

def check_card(card):
    from stage0_vendor.admission import CARDS
    require(card in (2,3) and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID'
            and os.environ['CUDA_VISIBLE_DEVICES']==str(card) and torch.cuda.device_count()==1
            and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==CARDS[card].removeprefix('GPU-'),
            'Physical GPU mismatch')

def pool_regions(tokens):
    b,n,w=tokens.shape
    side=math.isqrt(n)
    require(side*side==n and w==1152,'Unexpected patch grid')
    grid=tokens.transpose(1,2).reshape(b,w,side,side).float()
    return torch.nn.functional.adaptive_avg_pool2d(grid,(2,2)).flatten(2).transpose(1,2)

def frame_tokens(vision):
    raw=vision.pooler_output.float().cpu().numpy()
    global_vec=(raw/np.linalg.norm(raw,axis=1,keepdims=True)).astype('<f2')
    regions=pool_regions(vision.last_hidden_state).half().cpu().numpy()
    result=np.ascontiguousarray(np.concatenate((global_vec[:,None],regions),axis=1))
    require(np.isfinite(result).all(),'Invalid frame features')
    return result

def extract(card):
    from PIL import Image
    from transformers import AutoProcessor,SiglipModel
    from concurrent.futures import ThreadPoolExecutor
    check_card(card)
    registration=verify_registration()
    proc=AutoProcessor.from_pretrained(SIGMODEL,use_fast=False,local_files_only=True).image_processor
    model=SiglipModel.from_pretrained(SIGMODEL,dtype=torch.float16,local_files_only=True).to('cuda:0').eval()
    catalog=read(ART/'catalog.json')
    by_video=partition(catalog)
    def decode(group):
        rgb=[]
        for path in group:
            with Image.open(path) as im:
                rgb.append(im.convert('RGB'))
        return proc(images=rgb,return_tensors='pt').pixel_values.half()
    # A fixed 128-frame train batch per worker is checked before any cache writes.
    def encode(names):
        pixels=torch.cat(list(pool.map(decode,[names[j:j+16] for j in range(0,len(names),16)]))).to('cuda:0')
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            v=model.vision_model(pixel_values=pixels)
            return frame_tokens(v)

    with ThreadPoolExecutor(8) as pool:
        with np.load(ART/'reference-globals.npz') as archive:
            sample=archive[f'paths{card}'].tolist()
            reference=archive[f'globals{card}']
        vals=encode(sample)
        require(np.array_equal(vals[::16,0],reference),'Archived SigLIP global mismatch on card '+str(card))
        locked_json(ROOT/f'parity-{card}.json',dict(registration=registration,paths=sample[::16],
                    hashes=[hashlib.sha256(v[0]).hexdigest() for v in vals[::16]]))
        for vid in sorted(by_video)[card-2::2]:
            receipt=ROOT/(vid+'.json')
            path=ROOT/(vid+'.npy')
            if receipt.exists():
                validate_video(vid,registration,by_video[vid],catalog)
                continue
            start=time.monotonic()
            names=[p for cid in by_video[vid] for p in paths(catalog[cid])]
            require(len(set(names))==len(names),'Duplicate frame ID')
            values=np.concatenate([encode(names[k:k+128]) for k in range(0,len(names),128)])
            write_binary(path,lambda f:np.save(f,values,allow_pickle=False))
            save(receipt,dict(registration=registration,video=vid,offsets=offsets(by_video[vid],catalog),
                frame_ids_sha256=object_hash(names),frame_sha256=[hashlib.sha256(v).hexdigest() for v in values],
                sha256=sha(path),seconds=time.monotonic()-start,gpu=card))
            print(vid,len(names),flush=True)

def validate_video(vid,registration,cids,catalog):
    r=read(ROOT/(vid+'.json'))
    require(r['registration']==registration and r['video']==vid and r['offsets']==offsets(cids,catalog)
            and sha(ROOT/(vid+'.npy'))==r['sha256'] and r['frame_ids_sha256']==object_hash(
            [p for cid in cids for p in paths(catalog[cid])]),'Feature shard drift '+vid)
    spans=r['offsets']
    n=max(end for _,end in spans.values())
    data=np.load(ROOT/(vid+'.npy'),mmap_mode='r')
    require(data.shape==(n,5,1152) and data.dtype==np.dtype('<f2') and len(r['frame_sha256'])==n,
            'Invalid frame shard layout')
    return r

def freeze_features():
    registration=sha(ART/'freeze.json')
    catalog=read(ART/'catalog.json')
    receipts={}
    seconds={}
    count=0
    for vid,cids in partition(catalog).items():
        r=validate_video(vid,registration,cids,catalog)
        receipts[vid]=sha(ROOT/(vid+'.json'))
        seconds[vid]=r['seconds']
        count+=len(r['frame_sha256'])
    require(count==sum(c['count'] for c in catalog.values()),'Feature output census')
    locked_json(ROOT/'complete.json',dict(registration=registration,receipts=receipts,seconds=seconds,frames=count,
                parity={str(i):sha(ROOT/f'parity-{i}.json') for i in (2,3)}))
