"""Fail closed on peer data, authorizing only train or pinned open inputs."""
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import unquote,urlsplit
from paths_b import *

_export_path=ContextVar('text_export_database',default=None)

@contextmanager
def keyed_text_connection(path):
    permitted={BASE/'peroption_20261130'/n for n in ('texts.sqlite','siglip.sqlite','qwen.sqlite')}
    require(path in permitted,'Unknown text index')
    token=_export_path.set(path)
    try:
        yield
    finally:
        _export_path.reset(token)

def install():
    # The two bootstrap files are an authenticated open-only manifest and train split.
    packet=pinned(S1/'freeze.json')
    manifest=S1/'manifest.json'
    require(sha(manifest)==packet['launch_files'][str(manifest)],'Open guard source changed')
    opened=read(manifest)['questions']
    videos={r['row']['video_id'] for r in opened.values()}
    import json
    with (SPLIT/'train.jsonl').open() as f:
        videos.update(json.loads(line)['video_id'] for line in f)
    permitted={Path(p).resolve() for p in packet['launch_files']}|{p.resolve() for p in PINS}
    permitted.update({TRAIN,SPLIT/'train.jsonl',SPLIT/'inputs/train-top8.jsonl',
                      BASE/'frame_selector_20261127/siglip/features/train.sqlite',
                      S1/'protected-after.json'})
    permitted={p.resolve() for p in permitted}
    roots=(BASE,CODE.parents[1],CG,Path('/data1/ccchu/dataset'))
    def check(name):
        if not isinstance(name,(str,bytes,os.PathLike)):
            return
        p=Path(os.fsdecode(name)).resolve()
        if p==_export_path.get() or p in permitted or p.is_relative_to(ART) or not any(p.is_relative_to(r) for r in roots):
            return
        if p.is_relative_to(CODE.parent/'gpu_hold'):
            return
        if p.is_relative_to(CODE.parents[1]) and p.suffix in ('.py','.pyc','.sh'):
            return
        for root in (S1/'stage1/scores',ARCHIVE/'screen/scores'):
            if p.is_relative_to(root) and len(p.relative_to(root).parts)==3 and p.parent.name in opened:
                return
        if p.is_relative_to(MEM/'frames'):
            parts=p.relative_to(MEM/'frames').parts
            if parts[0] in videos and (parts[1:]==('.complete.json',) or
                    len(parts)==3 and p.suffix=='.jpg' and parts[1].startswith(parts[0]+'_')):
                return
        if p.parent==MEM/'caption_repair/captions_repaired' and p.suffix=='.json' and p.stem in videos:
            return
        raise PermissionError('Unapproved study data read: '+str(p))
    def hook(event,args):
        if event=='open' and args[2]&os.O_ACCMODE!=os.O_WRONLY:
            check(args[0])
        elif event=='sqlite3.connect':
            value=os.fsdecode(args[0])
            check(unquote(urlsplit(value).path) if value.startswith('file:') else value)
    sys.addaudithook(hook)
    return check
