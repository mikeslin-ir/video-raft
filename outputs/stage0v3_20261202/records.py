"""Checksummed, atomic per-shift score records shared by the workers and reporting."""
import math
from protocol import ALT, object_hash, read, save, require

def path(run,arm,u,k):
    return run/'scores'/arm/u/f'{k}.json'

def store(run,record):
    save(path(run,record['arm'],record['uid'],record['k']),dict(record=record,sha256=object_hash(record)))

def load(run,identity,arm,u,k,n):
    packet = read(path(run,arm,u,k))
    r = packet['record']
    require(object_hash(r)==packet['sha256'] and (r['freeze'],r['arm'],r['uid'],r['k'])==(identity,arm,u,k),
            f'Invalid receipt {arm}/{u}/{k}')
    v = r['aligned']
    require(len(v)==n and all(map(math.isfinite,v)) and abs(sum(math.exp(x) for x in v)-1)<1e-4,
            f'Invalid distribution {arm}/{u}/{k}')
    return r

def reusable(arm,star):
    if arm in ('REPLACE-GOLD','SHAM-REPLACE'):
        return ['FULL']
    if arm==ALT:
        return ['DONOR*'] + [f'DONOR_{i}' for i in range(1,9)]
    if arm=='GOLD':
        return [f'SINGLE_{i}' for i in range(1,9)]
    if star and arm in (f'SINGLE_{star}',f'DONOR_{star}'):
        return [arm.split('_')[0]+'*']
    return []
