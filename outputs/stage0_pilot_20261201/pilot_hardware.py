"""CPU-only admission controller. Only targeted physical indices may reach telemetry."""
from contextlib import contextmanager
import time
from pilot_common import CODE, MODEL, read, require
from stage0_vendor import holder_common
from stage0_vendor.holder_identity import holder, process_start

HOLD = CODE.parent/'gpu_hold'


def verify_shards(model=MODEL, manifest=None):
    specs = read(CODE/'hf-shards.json')['shards'] if manifest is None else manifest
    weights = read(model/'model.safetensors.index.json')['weight_map']
    require(set(weights.values()) == set(specs) and specs, 'Shard index differs from HF manifest')
    for filename,info in specs.items():
        size = (model/filename).stat().st_size
        require(size == info['bytes'], f'{filename} has {size} bytes; HF expects {info["bytes"]}')
    return {name:info['bytes'] for name,info in specs.items()}


@contextmanager
def release(indices, directory=HOLD, observe=None, identify=holder, start=process_start, pause=time.sleep):
    require(indices in ((2,),(3,),(2,3)), 'Only cards 2 and 3')
    observe = observe or (lambda i: holder_common.observation(str(i)))
    flags, seen = [], set()
    try:
        for i in indices:
            known = identify(i,directory)
            if known:
                seen.add(known)
            flag = directory/'release'/str(i)
            # A pre-existing flag belongs to another queue.
            flag.touch(exist_ok=False)
            flags.append(flag)
        consecutive = 0
        while consecutive < 2:
            ready = True
            for i in indices:
                known = identify(i,directory)
                if known:
                    seen.add(known)
                used,pids = observe(i)
                ready &= not pids and used < 1000
            ready &= not any(start(pid) == ticks for pid,ticks in seen)
            consecutive = consecutive+1 if ready else 0
            if consecutive < 2:
                pause(2)
        yield
    finally:
        for flag in flags:
            flag.unlink(missing_ok=True)


def worker_env(indices):
    require(indices in ((2,),(2,3)), 'Invalid stage binding')
    return dict(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=','.join(map(str,indices)),
                VLLM_WORKER_MULTIPROC_METHOD='spawn')
