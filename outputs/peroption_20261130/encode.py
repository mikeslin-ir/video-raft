"""Use the frame pipeline's SigLIP processor and the retriever's last-token Qwen encoder."""
import os
import sqlite3
import sys
import time
from contextlib import closing
from types import SimpleNamespace
import numpy as np

from corpus import ART, CODE, CORPUS, SNAPSHOT, ro
from paths import read, sha, write

sys.path.insert(0,str(CODE.parent/'encoder_check_20261126'))
from features import Frozen, batches, normalized, processor
sys.path.insert(0,str(CODE.parents[1]))
from utils.retrieval import DEFAULT_RETRIEVAL_INSTRUCTION

LIMITS={'siglip':64,'qwen':8192}
DIMS={'siglip':1152,'qwen':2560}


def input_text(role,text,name):
    if role=='query' and name=='qwen':
        return f'Instruct: {DEFAULT_RETRIEVAL_INSTRUCTION}\nQuery: {text}'
    return text


def run(name,lengths_only=False):
    started=time.monotonic()
    source_sha=sha(CORPUS)
    assert source_sha==read(ART/'corpus.json')['sha256']
    if name=='siglip':
        tokenizer=processor(name).tokenizer
        model=None if lengths_only else Frozen(name,'cuda:0')
    else:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(SNAPSHOT,padding_side='left',local_files_only=True)
        assert read(CODE.parent/'cgbench/simple_frames/retrieval_config.json')['embedding_max_length']==LIMITS[name]
        if not lengths_only:
            from data_script.construct_evidence import Embeddings
            model=Embeddings(SimpleNamespace(embedding_batch_size=48,embedding_max_length=LIMITS[name],
                                            embedding_device='cuda:0',embedding_model=str(SNAPSHOT)))
    with closing(ro(CORPUS)) as refs, closing(sqlite3.connect(ART/(name+('-lengths' if lengths_only else '')+'.sqlite'))) as db:
        db.executescript("""create table if not exists vectors(id integer primary key,n integer,vec blob);
                            create table if not exists meta(k text primary key,v text);""")
        identity=f'{source_sha}/{name}/v1'
        db.execute("insert or ignore into meta values('identity',?)",(identity,))
        assert dict(db.execute('select * from meta'))['identity']==identity
        have={i for i, in db.execute('select id from vectors')}
        rows=list(refs.execute("select id,role,text from texts where role='query' or ?='qwen' order by id",(name,)))
        todo=[r for r in rows if r[0] not in have]
        # Group similar lengths to limit padding cost for the Qwen transformer.
        todo.sort(key=lambda r:len(r[2]))
        for batch in batches(todo,256 if lengths_only else 48):
            texts=[input_text(role,t,name) for _,role,t in batch]
            if lengths_only:
                ns=list(map(len,tokenizer(texts,padding=False,truncation=False,verbose=False)['input_ids']))
                blobs=[None]*len(ns)
            else:
                if name=='siglip':
                    raw,ns=model.texts(texts)
                else:
                    ns=list(map(len,tokenizer(texts,padding=False,truncation=False,verbose=False)['input_ids']))
                    raw=model.encode(texts)
                assert raw.shape==(len(texts),DIMS[name])
                blobs=[v.tobytes() for v in normalized(raw)]
            with db:
                db.executemany('insert into vectors values(?,?,?)',[(r[0],n,b) for r,n,b in zip(batch,ns,blobs,strict=True)])
        assert db.execute('select count(*) from vectors').fetchone()[0]==len(rows)
        ns=dict(db.execute('select id,n from vectors'))
        counts={}
        for split,kind,key in refs.execute('select split,kind,id from refs'):
            if key in ns:
                pair=counts.setdefault(split+'/'+kind,[0,0])
                pair[0]+=1
                pair[1]+=int(ns[key]>LIMITS[name])
        with db:
            db.execute("insert or replace into meta values('complete','1')")
    result=dict(unique=len(rows),counts_total_truncated=counts,seconds=time.monotonic()-started)
    write(name+('-token-census' if lengths_only else '-encoded')+'.json',result)
    print(name,'token census' if lengths_only else 'GPU encoding',result,flush=True)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:]==['lengths'])
