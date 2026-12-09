"""Match the solver's V0 control inputs to the receipted nb-s42 test view."""
from functools import lru_cache
import hashlib
from pathlib import Path

from binding import baseline, baseline_jobs
from envstudy import read, save, sha


@lru_cache(None)
def processor(model):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(model,local_files_only=True)


def control_inputs(row, cfg, proc):
    messages, _, _ = baseline.build(row,cfg)
    prompt = baseline.render(proc,messages)
    paths = [block['image'] for message in messages if isinstance(message['content'],list)
             for block in message['content'] if block['type']=='image']
    return dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),frame_paths=paths)


@lru_cache(maxsize=1)
def archive():
    cell = ('nb-s42','test','top8')
    folder = baseline_jobs.folder(*cell)
    path = baseline_jobs.prediction_path(*cell)
    receipt = read(folder/'complete.json')
    cfg_path = folder/'run_config.json'
    if sha(path)!=receipt['predictions'] or sha(cfg_path)!=receipt['config']:
        raise ValueError('Historical nb-s42 prediction or configuration digest mismatch')
    cfg = read(cfg_path)
    source = Path(cfg['data'])
    if sha(source)!=cfg['input_sha256']:
        raise ValueError('Historical nb-s42 test input digest mismatch')
    proc = processor(cfg['model'])
    records = list(baseline.rows(path))
    predictions = {r['uid']:r for r in records}
    if len(predictions)!=len(records):
        raise ValueError('Duplicate UIDs in the archived predictions')
    refs = {}
    for row in baseline.rows(source):
        uid = row['uid']
        if uid in refs:
            raise ValueError(f'Duplicate archive UID {uid}')
        baseline_jobs.validate(predictions[uid],row,'top8')
        refs[uid] = dict(inputs=control_inputs(row,cfg,proc),correct=predictions[uid]['correct'])
    if (refs.keys()!=predictions.keys() or len(refs)!=receipt['rows'] or
            (sum(r['correct'] for r in refs.values()),len(refs))!=(425,922)):
        raise ValueError('Invalid archived nb-s42 control')
    return refs


def gate(records, out, fixture_uids=None):
    refs = archive()
    if fixture_uids is not None:
        refs = {u:refs[u] for u in fixture_uids}
    missing = sorted(refs.keys()-records.keys())
    extra = sorted(records.keys()-refs.keys())
    mismatches = {}
    flips = []
    for u in sorted(refs.keys() & records.keys()):
        rec, ref = records[u], refs[u]
        fields = [k for k,v in ref['inputs'].items() if rec.get('inputs',{}).get(k)!=v]
        if rec.get('uid')!=u:
            fields.append('uid')
        if fields:
            mismatches[u] = fields
        if rec['correct']!=ref['correct']:
            flips.append(dict(uid=u,fresh=rec['correct'],archived=ref['correct']))
    result = dict(correct=sum(r['correct'] for r in records.values()),n=len(records),
                  archived_correct=sum(r['correct'] for r in refs.values()),archived_n=len(refs),
                  disagreement_count=len(flips),disagreements=flips,missing=missing,extra=extra,
                  input_mismatches=mismatches,passed=not (missing or extra or mismatches))
    save(out/'baseline-gate.json',result)
    if not result['passed']:
        (out/'REPORT.md').write_text('# Retriever/even input mismatch\n\nSee baseline-gate.json for affected UIDs and fields.\n')
        raise ValueError(f'Historical control input mismatch. See {out}/baseline-gate.json')
    return result


def control_summary(result):
    n, a = result['n'],result['archived_n']
    flips = ', '.join(f"{r['uid']} ({int(r['archived'])}→{int(r['fresh'])})" for r in result['disagreements'])
    return (f"Retriever/even grammar accuracy: fresh {result['correct']}/{n} ({100*result['correct']/n:.2f}%), "
            f"archived {result['archived_correct']}/{a} ({100*result['archived_correct']/a:.2f}%).\n"
            f"Correctness disagreements ({result['disagreement_count']}, archived→fresh): {flips or 'none'}.")
