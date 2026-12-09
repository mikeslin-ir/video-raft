"""Validation references using the production score_view and its two-engine batch split."""
import json

import numpy as np

from binding import baseline, read, save
from metrics import cluster_ci
from rank_diagnostic import ROOT, WARM, F1
from training import Dataset, load, prepare_model, score_view

REFERENCE = ROOT/'predictions'/F1/'val/500.json'
METHODS = {'F0 best': 'fs', 'SigLIP top-6': 'simtopk', 'even-6': 'even'}


def half_batches(uids, shard):
    # Mirrors score_view's groups of four and PairedSolver.batch's ceiling split.
    for start in range(0, len(uids), 4):
        batch = uids[start:start+4]
        cut = (len(batch)+1)//2
        half = batch[:cut] if shard == 0 else batch[cut:]
        if half:
            yield half


def score_shard(cfg, solver, data, uids, shard, out):
    model = prepare_model('siglip', cfg, data.device)
    model.load_state_dict(load(WARM/'best.pt', data.device))
    # scores (Solver.rewards) and validated prediction batches have a private DB per shard.
    db = solver.db
    db.execute('CREATE TABLE IF NOT EXISTS batches (method TEXT, uids TEXT, predictions TEXT NOT NULL, '
               'PRIMARY KEY(method, uids))')
    for method in METHODS.values():
        result = []
        for half in half_batches(uids, shard):
            key = json.dumps(half)
            cached = db.execute('SELECT predictions FROM batches WHERE method=? AND uids=?', (method,key)).fetchone()
            if cached is None:
                batch = []
                score_view(data, model, solver, 'top8', method, method+'-top8', half, batch.append, cfg)
                with db:
                    db.execute('INSERT INTO batches VALUES (?,?,?)', (method, key, json.dumps(batch, allow_nan=False)))
            else:
                batch = json.loads(cached[0])
            if [r['uid'] for r in batch] != half:
                raise ValueError('Incomplete or reordered prediction batch')
            result.extend(batch)
        save(out/f'{method}-shard{shard}.json', result)


def make_report(out, questions, fixture=False):
    uids = list(questions)
    ref = read(REFERENCE)
    ref_map = {r['uid']:r for r in ref}
    if len(ref_map) != len(ref) or (not fixture and (len(uids) != baseline.COUNTS['val'] or set(uids) != ref_map.keys())):
        raise ValueError('F1 reference coverage mismatch')
    f1 = [ref_map[u] for u in uids]
    videos = [questions[u]['video_id'] for u in uids]
    report = dict(cpu_fixture=fixture, questions=len(uids), videos=len(set(videos)), reference=str(REFERENCE),
                  bootstrap=dict(samples=5000, seed=42, cluster='video_id'), methods={})
    def metrics(records):
        for u,r in zip(uids, records, strict=True):
            if (r['uid'],r['video_id'],r['gold_answer']) != (u,questions[u]['video_id'],questions[u]['answer']):
                raise ValueError('Prediction and manifest disagree')
        return np.array([[100*int(r['correct']), r['logp_gold']] for r in records], dtype=float)
    base = metrics(f1)
    report['F1_step500'] = dict(zip(('accuracy_pct', 'mean_logp_gold'), base.mean(axis=0)))
    for label, method in METHODS.items():
        records = [r for shard in (0,1) for r in read(out/f'{method}-shard{shard}.json')]
        by_uid = {r['uid']: r for r in records}
        if len(records) != len(by_uid) or set(uids) != by_uid.keys():
            raise ValueError(f'{method} shard coverage mismatch')
        values = metrics([by_uid[u] for u in uids])
        diff = values-base
        report['methods'][label] = dict(accuracy_pct=values[:,0].mean(), mean_logp_gold=values[:,1].mean(),
                                        delta_accuracy_pp=cluster_ci(videos,diff[:,0]),
                                        delta_mean_logp_gold=cluster_ci(videos,diff[:,1]))
    save(out/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report
