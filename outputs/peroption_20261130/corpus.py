"""Unlettered text corpus and stable per-question/per-clip lookup for both encoders."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
import sqlite3

from paths import ART, CODE, ROOT, read, sha, write
from vendor.utils.data import question_options

FRAME = ROOT/'frame_selector_20261127'
SPLITS = ('train','val','test')
CORPUS = ART/'texts.sqlite'
SIGENV = '/home/ccchu/miniconda3/envs/video-raft/bin/python'
QENV = '/data2/ccchu/envs/video-raft-qwen35/bin/python'
SNAPSHOT = Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b'


def ro(p):
    return sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)


def build():
    tmp = ART/'texts-build.sqlite'
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db:
        db.executescript("""
          CREATE TABLE texts(id INTEGER PRIMARY KEY, role TEXT, text TEXT, UNIQUE(role,text));
          CREATE TABLE refs(split TEXT,kind TEXT,owner TEXT,pos INTEGER,id INTEGER,
                            PRIMARY KEY(split,kind,owner,pos)) WITHOUT ROWID;
          CREATE INDEX by_id ON refs(id);
        """)
        cache = {}
        def add(split,kind,owner,pos,text):
            assert text.strip(), (split,kind,owner,pos)
            key = ('document' if kind=='sentence' else 'query', text)
            if key not in cache:
                cache[key] = db.execute('insert into texts(role,text) values (?,?)',key).lastrowid
            db.execute('insert into refs values (?,?,?,?,?)',(split,kind,owner,pos,cache[key]))
        for split in SPLITS:
            m = read(FRAME/'manifests'/f'{split}.json')
            candidates = set()
            for u,e in sorted(m['entries'].items()):
                options,embedded = question_options(e['q'])
                stem = e['q']['question'].strip()
                if embedded:
                    stem = re.split(r'(?m)^\s*(?:\([A-Z]\)|[A-Z][.)])\s*',stem,maxsplit=1)[0].strip()
                add(split,'stem',u,0,stem)
                for i,l in enumerate(sorted(options)):
                    option = options[l].strip()
                    add(split,'option',u,i,option)
                    add(split,'joint',u,i,stem+' '+option)
                candidates.update(e['top32'])
            for c in sorted(candidates):
                caption=m['clips'][c]['caption'].strip()
                sentences = re.split(r'(?<=[.!?])\s+|\n+',caption)
                for i,s in enumerate(sentences):
                    add(split,'sentence',c,i,s.strip())
            db.commit()
        counts = list(db.execute('select split,kind,count(*),count(distinct owner),count(distinct id) from refs group by split,kind'))
    tmp.replace(CORPUS)
    write('corpus.json',dict(columns=['split','kind','references','owners','unique_text_ids'],counts=counts,
                              unique=len(cache),sha256=sha(CORPUS)))
    for r in counts:
        print(*r)
    print('Unique text IDs',len(cache))


if __name__=='__main__':
    build()
