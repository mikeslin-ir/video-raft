"""Exercise S7 admission loss with a committed Qwen shard and an unfinished queue job."""
import time
from context_z import ART, check, key, signed, verified

def recovery_encoder(card,make_encoder,identity):
    import s7_features as features
    from unittest.mock import patch
    root = ART/'smoke/lvbench'
    lost,recovered = root/'lost.json',root/'recovered.json'
    if card==1 and not recovered.exists():
        deadline = time.monotonic()+180
        while not lost.exists():
            check(time.monotonic()<deadline,'GPU 0 did not commit the first Qwen shard within 180 seconds')
            time.sleep(0.5)
    # S7 binds local_db in the encoder closure. Interrupt on the second shard open.
    local = features.local_db
    if card==0 and not lost.exists():
        paths = []
        batch = None
        def shard_path(name,part):
            path = local(name,part)
            if paths:
                from contextlib import closing
                import sqlite3
                with closing(sqlite3.connect(paths[0])) as db:
                    keys = set(db.execute('select role,text from vectors'))
                first = [v for v in batch if local(name,features.shard(*v))==paths[0]]
                check(first and all(tuple(v) in keys for v in first),'Missing committed first shard')
                signed(lost,dict(card=card,batch=key(batch),committed=len(first)))
                raise SystemExit(75)
            paths.append(path)
            return path
        with patch.object(features,'local_db',shard_path):
            encode = make_encoder('qwen',identity)
        def interrupted(items):
            nonlocal batch
            batch = items
            encode(items)
            raise ValueError('Expected a partial Qwen batch interruption')
        return interrupted
    encode = make_encoder('qwen',identity)
    def finish(items):
        encode(items)
        if lost.exists() and key(items)==verified(lost)['batch'] and not recovered.exists():
            check(card==1,'Expected GPU 1 to recover GPU 0 work')
            signed(recovered,dict(card=card,batch=key(items)))
    return finish
