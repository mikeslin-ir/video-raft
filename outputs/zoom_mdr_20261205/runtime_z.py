"""Adapt the v5 reader cache and S7 queue to this study's own writable root."""
from context_z import ART, HERE, OUT, check, sha, verified, signed
import hardware as hw

def hardware():
    hw.ART,hw.CODE = ART,HERE
    return hw

def smoke_score_path(cell,k):
    ident = reader_v5.cache_key(cell,k)
    return ART/'smoke/scores'/ident[:2]/(ident+'.json')

def setup(stage=None):
    import reader_v5 as r
    from layouts import activate
    activate()
    hardware()
    r.ROOT,r.hardware = ART,hardware
    smoke = (stage or '').startswith('smoke/')
    r.reader_id,r.read = _baseline_id,_baseline_read
    trained = (stage or '').endswith('/trained') or (stage or '').startswith('m2smoke/')
    if trained:
        from m2_adapter import finished
        path,digest = finished(smoke=stage.startswith('m2smoke/'))
        r.reader_id = lambda: digest
        # The scorer loads its adapter from this config. All other reads and
        # the parity-verified processor, renderer and scoring loop stay shared.
        r.read = lambda p: dict(_baseline_read(p),adapter=str(path)) if p==r.v4.CFG else _baseline_read(p)
    timed = stage=='smoke/timing'
    r.length_batches = (lambda jobs:[[j] for j in jobs]) if timed else _production_batches
    r.receipt_path = smoke_score_path if smoke else _shared_score_path
    r.archive = (lambda *args,**kwargs:None) if smoke or trained else archive
    return r

def archive(cell,k,n,test=False,validation=None):
    import reader_v5 as r
    from v5_common import ROOT as prior
    from pathlib import Path
    ident = r.cache_key(cell,k)
    path = prior/'scores'/ident[:2]/(ident+'.json')
    if path.is_file():
        obj = verified(path)
        check((obj['reader'],obj['cell'],obj['shift'])==(r.reader_id(),cell,k),'Invalid v5 cache binding')
        r.scores_ok(obj['displayed'],n)
        result = obj['displayed'],[str(path),sha(path)]
    elif validation in ('open','lvbench'):
        # Open baselines are already imported. A miss runs fresh; the
        # historical open index would decode answer-bearing manifests.
        return None
    else:
        result = _historical(cell,k,n,test,validation)
    if result:
        values,source = result
        if source[0]=='S7':
            h=cell['hash']
            path=r.s7.ART/'test/scores'/h[:2]/(h+'.json')
        else:
            path=Path(source[0])
        return values,dict(archive=str(path),sha256=sha(path),proof=source)
    return None

import reader_v5
_baseline_id,_baseline_read = reader_v5.reader_id,reader_v5.read
_historical = reader_v5.archive
_shared_score_path = reader_v5.receipt_path

_production_batches = reader_v5.length_batches
