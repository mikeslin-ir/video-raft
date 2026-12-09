"""Seek tables for the frozen ZIP_STORED evidence banks and render catalog."""
import hashlib
import json

# A6's audited split projection, reused under the P1 process-wide input policy.
from p1_common import DATA, STUDY
from context_z import check
CODE = STUDY/'a6'
OPEN_INDEX = DATA/'stage1_clue_20261203/open-row-index.json'
BANKS = {s:DATA/'peroption_20261130'/('evidence-'+t+'.npz') for s,t in [('open','val'),('held','train')]}
CATALOG = DATA/'selector_b_20261203/catalog.json'
from export_open import SOURCE_HASHES, audited_source, rows
from populations import render_clip

# NPY payload starts in the audited sources, in the same convention as export_open.
# Count and item shape determine the exact byte range of one row.
MEMBERS = {
    'uids': ('<U5', (), 186, 186),
    'nclips': ('<i8', (), 13469, 90973),
    'nopts': ('<i8', (), 9593, 64953),
    'clip_rows': ('<i4', (32,), 17348, 116996),
    'rel': ('<f4', (32,13), 4826713, 33687817),
    'option': ('<f4', (32,8,5), 2466208, 17155152),
    'clip_ids': ('<U23', (), 76546, 530498),
}
# File size and nanosecond ctime identify the exact layout before the first seek.
SOURCES = {'open': (5594284, 1795984267797414748), 'held': (39061340, 1795984261925396528)}
CATALOG_SOURCE = (47912704, 1796278086921026534)
COUNTS = {'open': (461,5446), 'held': (3229,36938)}
OFFSET_SHA = {'open': 'da33dc993f35bed96044084076a4f4c728e0d4a7e35ce87713b0e2147b7f499e',
              'held': '6774dfffcd305f3e2455cdfdc91015bad467f01466e52ae6dcde6f4087aed154'}
CATALOG_SHA = {'open': 'bf38c069b5b4a7a9c813ad6c17991b7e3e7ea913b0b315f34058a752a7e4bd71',
               'held': 'd58aa574b7e20dfc57bd0423b722eaff7568f97eb61100d9b0fc803159884f3f'}


def pinned_index(path, digest):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==digest, 'Row index changed '+str(path))
    return json.loads(raw)


def split_offsets(split):
    return pinned_index(CODE/(split+'-offsets.json'), OFFSET_SHA[split])


def catalog_projection(offsets, expected_digest):
    records = {}
    digest = hashlib.sha256()
    with audited_source(CATALOG, *CATALOG_SOURCE) as stream:
        for j in sorted(map(int,offsets)):
            start, size = offsets[str(j)]
            stream.seek(start)
            raw = stream.read(size)
            check(len(raw)==size, 'Incomplete CG catalog record')
            digest.update(raw)
            records[j] = raw
    check(digest.hexdigest()==expected_digest, 'CG render catalog projection changed')
    return records


def load_inputs(split, questions):
    offsets = split_offsets(split)
    index = (pinned_index(OPEN_INDEX, SOURCE_HASHES[OPEN_INDEX.name])
             if split=='open' else offsets['uids'])
    check(index.keys()==questions.keys(), 'Indexed CG population')
    uids = list(questions)
    positions = [index[u] for u in uids]
    catalog_rows = offsets['catalog']
    nquestions, nrecords = COUNTS[split]
    with audited_source(BANKS[split], *SOURCES[split]) as stream:
        def fetch(name, indices, count):
            dtype, shape, val, train = MEMBERS[name]
            return rows(stream, (val if split=='open' else train, dtype, shape), indices, count)

        check(fetch('uids',positions,nquestions).tolist()==uids, 'Indexed CG UID order')
        lengths, options, ranks, rel, option = (
            fetch(name,positions,nquestions) for name in ('nclips','nopts','clip_rows','rel','option'))
        check(all(16<=n<=ranks.shape[1] for n in lengths), 'Invalid retrieval length')
        ranked = [row[:n] for row,n in zip(ranks,lengths,strict=True)]
        used = sorted({int(j) for row in ranked for j in row})
        check(set(used)==set(map(int,catalog_rows)), 'Indexed CG catalog positions')
        names = dict(zip(used,fetch('clip_ids',used,nrecords).tolist(),strict=True))

    clips = {}
    for j,raw in catalog_projection(catalog_rows,CATALOG_SHA[split]).items():
        cid = names[j]
        clip = json.loads(raw)
        check(clip['clip_id']==cid, 'Indexed CG catalog identity')
        clips[cid] = render_clip(clip)

    bank, ids = {}, {}
    for i,u in enumerate(uids):
        n, m = lengths[i], options[i]
        check(m==len(questions[u]['row']['options']), 'CG option count '+u)
        bank[u] = rel[i,:n], option[i,:n,:m]
        ids[u] = [names[j] for j in ranked[i]]
    return bank, ids, clips
