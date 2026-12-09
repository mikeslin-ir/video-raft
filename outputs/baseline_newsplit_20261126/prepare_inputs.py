"""Publish the independently available solver views, then freeze retrieval tails when complete."""
from contextlib import ExitStack
from retrieval import Corpus
from study import *
from data_script.construct_evidence import frame_evidence, gold_ids
from scripts.prepare_oracle import oracle_row
from design import evenly, plan

def v0(c,r,partition):
    a = c.archive[r['uid']].copy()
    for key in ('uid','video_id','question','options','answer','question_type','clue_intervals'):
        assert r[key]==a[key]
    clips = c.pool[r['video_id']]
    by_id = {clip['clip_id']:clip for clip in clips}
    assert gold_ids(r,clips)==a['gold_evidence_ids']
    assert len(a['evidence'])==8
    for i,e in enumerate(a['evidence'],1):
        assert e==dict(frame_evidence(by_id[e['clip_id']],i),retrieval_rank=i,retrieval_score=e['retrieval_score'])
    a['source_split'] = a.pop('split')
    a['split'] = {'val':'validation'}.get(partition,partition)
    role = 'evaluation' if partition=='test' else a['split']
    a['vts_protocol_role'] = role+'_retrieved'
    return a

def oracles(row,clips):
    pool = {c['clip_id']:c for c in clips}
    ids = row['gold_evidence_ids']
    chosen = evenly(sorted(ids,key=lambda k:(pool[k]['start_time'],k)),8)
    gold = oracle_row(dict(row,gold_evidence_ids=chosen),pool)
    if gold is None:
        raise ValueError(f"No gold for {row['uid']}")
    # Cap once before calling clue_bound.plan; its fallback and frame budget are unmodified.
    spec = plan(gold,'G-clue48')
    gold.update(gold_evidence_ids=ids,oracle_gold_count=len(ids),oracle_truncated=len(ids)>8,
                vts_protocol_role=('validation' if row['split']=='validation' else 'evaluation')+'_oracle')
    evidence = [dict(e,frame_paths=c['frames']) for e,c in zip(gold['evidence'],spec['clips'])]
    return gold, dict(gold,evidence=evidence,source_uid=row['uid'],view='G-clue48'), spec

def prepare_views(c):
    INPUT.mkdir(exist_ok=True)
    for split,group in c.splits.items():
        views = ['top8'] if split=='train' else ['top8','gold-V0','gold-clue48']
        with ExitStack() as stack:
            handles = {v:stack.enter_context(tempfile.NamedTemporaryFile('w',dir=INPUT,delete=False)) for v in views}
            for r in group:
                row = v0(c,r,split)
                handles['top8'].write(serialize(row))
                if split!='train':
                    gold,clue,_ = oracles(row,c.pool[r['video_id']])
                    handles['gold-V0'].write(serialize(gold))
                    handles['gold-clue48'].write(serialize(clue))
        for v,f in handles.items():
            os.replace(f.name,view_path(split,v))
    paths = [view_path(s,v) for s in COUNTS for v in (('top8',) if s=='train' else ('top8','gold-V0','gold-clue48'))]
    save(INPUT/'views.json',dict(splits={s:split_hash(g) for s,g in c.splits.items()},
                                files={p.name:digest(p) for p in paths}))

def verified_views():
    meta = read(INPUT/'views.json')
    assert meta['splits']=={s:split_hash(g) for s,g in split_rows().items()}
    assert all(digest(INPUT/k)==v for k,v in meta['files'].items())
    return meta

def prepare_ranks(c):
    raw, ranks = {},{}
    for vid,group in c.groups.items():
        for r in c.rank(vid,group):
            ranks[r['uid']] = c.pinned(r)
            raw[r['uid']] = [x['clip_id'] for x in r['candidates'][:8]]
    paths = []
    for s,group in c.splits.items():
        path = view_path(s,'top32')
        for q in group:
            rec = ranks[q['uid']]
            by_id = {clip['clip_id'] for clip in c.pool[q['video_id']]}
            ids = [x['clip_id'] for x in rec['candidates']]
            assert set(ids)<=by_id and len(ids)==min(32,len(by_id))
        atomic(path,''.join(serialize(ranks[q['uid']]) for q in group))
        paths.append(path)
    save(INPUT/'ready.json',dict(views_sha256=digest(INPUT/'views.json'),
            files={p.name:digest(p) for p in paths},
            raw_ordered_top8_matches=sum(raw[u]==[e['clip_id'] for e in c.archive[u]['evidence']] for u in raw),
            questions=len(ranks)))

def verified_ready():
    verified_views()
    meta = read(INPUT/'ready.json')
    assert meta['views_sha256']==digest(INPUT/'views.json') and meta['questions']==sum(COUNTS.values())
    assert all(digest(INPUT/k)==v for k,v in meta['files'].items())

if __name__=='__main__':
    cpu_only()
    c = Corpus()
    if sys.argv[1:]==['--available-views']:
        prepare_views(c)
    elif not sys.argv[1:]:
        if not (INPUT/'views.json').exists():
            prepare_views(c)
        verified_views()
        inv = c.inventory()
        if inv['missing_queries'] or inv['missing_docs']:
            sys.exit(f"Need embed: {inv['missing_queries']} queries, {inv['missing_docs']} clips")
        prepare_ranks(c)
        verified_ready()
    else:
        sys.exit('Unexpected arguments')
