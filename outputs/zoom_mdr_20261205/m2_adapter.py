"""Bind trained readers, caches and downstream admissions to published bytes."""
from context_z import ART, HERE, check, key, sha, verified

def files(folder):
    return {name:sha(folder/name) for name in ('adapter_config.json','adapter_model.safetensors')}

def finished(root=ART, identity=None, smoke=False):
    stage = 'm2smoke' if smoke else 'm2train'
    path = root/stage/'adapter'
    record = verified(path.parent/'finished.json')
    check(record['registration']==(identity or sha(HERE/'registration.json')) and
          record['stage']==stage and record['updates']==(20 if smoke else 368),'Unfinished or stale adapter')
    pins = files(path)
    check(record['files']==pins and record['adapter_digest']==key(pins),'Adapter digest mismatch')
    return path,record['adapter_digest']
