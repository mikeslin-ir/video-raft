"""Token census of representative deterministic selections at each real pool's frame budget."""
import math
import sqlite3
import json
from contextlib import closing

from binding import HERE, DATA, ENCODERS, KINDS, SPLITS, baseline, baseline_jobs, read, save, require_cpu, digest
from warmup_sweep import OBSERVED_EPOCH_SECONDS
from budget import counts
from frame_data import manifest, pool, schedule, design


def census(mode='per_clip'):
    from transformers import AutoProcessor
    require_cpu()
    proc = AutoProcessor.from_pretrained(baseline.ORIGINAL['model'],local_files_only=True)
    c = baseline_jobs.config('nb-s42','val','top8')
    lengths = {}
    short = {}
    for s in SPLITS:
        store = read(manifest(s))
        lengths[s] = {}
        clips = store['clips']
        short[s] = dict(unique_short=sum(len(c['paths']) <= 6 for c in clips.values()), unique_total=len(clips))
        for kind in KINDS:
            sizes = [len(clips[e['clip_id']]['paths']) for entry in store['entries'].values()
                     for e in entry[kind]['evidence']]
            short[s][kind] = dict(short=sum(n <= 6 for n in sizes), total=len(sizes))

        for u in store['entries']:
            pair = {}
            for kind in KINDS:
                p = pool(store,u,kind)
                ids = p.v0() if mode == 'per_clip' else design.evenly(list(range(len(p.paths))),48)
                if mode == 'per_clip':
                    assert [len(e['frame_paths']) for e in p.row['evidence']] == [min(6,n) for n in p.clip_sizes()]
                pair[kind] = counts(proc,p.choice(ids,'budget'),c)
            lengths[s][u] = pair
        print('Counted grammar and letter tokens for both pools:',s,len(store['entries']),flush=True)
    save(census_path(mode),lengths)
    save(DATA/'short-clips.json',short)


def census_path(mode):
    return DATA / ('token-census-per-clip.json' if mode == 'per_clip' else 'token-census.json')


def feature_plan(frames, questions):
    from common import DATA as old, MODELS, VARIANTS
    archived = old/'val.json'
    val_sha = digest(archived)
    sample_paths = read(archived)['paths'][:4096]
    plan = {}
    for name, (key,width) in ENCODERS.items():
        source = old/(key+'.sqlite')
        reuse = 0
        if source.is_file():
            with closing(sqlite3.connect(source.as_uri()+'?mode=ro', uri=True)) as db:
                meta = dict(db.execute('SELECT k,v FROM metadata'))
                if json.loads(meta.get('signature','null')) == [val_sha,str(MODELS[key]),False,'normalized-f16-v1']:
                    reuse = db.execute('SELECT count(*) FROM images').fetchone()[0]
        # Estimate final on-disk pages, including the path index and SQLite row packing.
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE TABLE images (id TEXT PRIMARY KEY, vec BLOB NOT NULL)')
            db.executemany('INSERT INTO images VALUES (?,zeroblob(?))', ((p,2*width) for p in sample_paths))
            pages, = db.execute('PRAGMA page_count').fetchone()
            size, = db.execute('PRAGMA page_size').fetchone()
        fps = 160 if key=='clip' else 50   # planning assumptions per admitted GPU
        todo = frames-reuse
        plan[name] = dict(reusable_val=reuse,new_images=todo,assumed_images_per_gpu_s=fps,
                          two_gpu_image_wall_h=todo/fps/7200, gpu_h=todo/fps/3600,
                          cold_gpu_h=frames/fps/3600, image_vector_bytes=frames*2*width,
                          approx_store_gib=(frames+len(VARIANTS)*questions)*pages*size/len(sample_paths)/2**30)
    return plan


def estimate(cfg):
    mode = cfg.get('budget_mode','per_clip')
    lengths = read(census_path(mode))
    inv = read(DATA/'census.json')
    rate = 2.08/2500/3600
    pools = cfg.get('f1_pools', 'mixed')
    training = schedule(lengths['train'],cfg['seed'],pools)
    pool_counts = {k:sum(kind==k for _,kind in training) for k in KINDS}
    means = {k:sum(lengths['train'][u][k][1] for u,kind in training if kind==k)/n if n else None
             for k,n in pool_counts.items()}
    g = cfg['group_size']
    f1_h = sum(lengths['train'][u][kind][1] for u,kind in training)*g*rate
    val_tokens = sum(sum(v['top8']) for v in lengths['val'].values())
    nsteps = len(training)*cfg['epochs']
    checks = math.ceil(nsteps/cfg['val_every'])
    val_h = val_tokens*checks*rate
    eval_h = 3*sum(sum(pair[k]) for pair in lengths['test'].values() for k in KINDS)*rate
    noise_q = training[:cfg['noise_questions']]
    noise_h = sum(lengths['train'][u][kind][1] for u,kind in noise_q)*4*rate
    # Exact schedules for later epochs can differ in assigned arm.
    train_h = sum(sum(lengths['train'][u][k][1] for u,k in schedule(lengths['train'],cfg['seed']+epoch,pools))*g*rate
                  for epoch in range(cfg['epochs']))
    warm_h = cfg['warm_epochs'] * OBSERVED_EPOCH_SECONDS / 3600
    opt_h = nsteps*.05/3600
    frames = sum(v['frames'] for v in inv.values())
    plans = feature_plan(frames,sum(len(v) for v in lengths.values()))
    feature = {k:p['gpu_h'] for k,p in plans.items()}
    total = {}
    for k,feat in feature.items():
        total[k] = {tag:feat+warm_h+opt_h+factor*(train_h+val_h+noise_h+eval_h)
                    for tag,factor in [('conservative',1.),('likely',.35)]}
    eval_by_pool = {k:.35*3*sum(sum(pair[k]) for pair in lengths['test'].values())*rate for k in KINDS}
    wall = dict(warmup=warm_h, noise=.35*noise_h, grpo=.35*(train_h+val_h)/2+opt_h,
                eval=max(eval_by_pool.values()), eval_by_pool=eval_by_pool)
    pilot_timing = {}
    if pools == 'top8' and mode == 'per_clip' and g == 8:
        pilot = read(DATA/'siglip/pilot-f179b45a0f8adceb/pilot_report.json')
        cells = [pilot['pools'][k] for k in ('top8_with_clue','top8_without_clue')]
        seconds = sum(c['groups']*c['seconds_per_step'] for c in cells)/sum(c['groups'] for c in cells)
        # The paired pilot times include both engines and the selector update.
        pilot_timing['pilot_top8_seconds_per_step'] = seconds
        wall.update(grpo_training=nsteps*seconds/3600, grpo_validation=.35*val_h/2)
        wall['grpo'] = wall['grpo_training'] + wall['grpo_validation']
    return dict(likely_two_gpu_wall_h=wall,budget_mode=mode, short_clips=read(DATA/'short-clips.json'), frames=frames, by_split=inv, image_extraction=plans,
                features_h=feature, features_cold_h={k:p['cold_gpu_h'] for k,p in plans.items()},
                train_questions=len(training),pool_counts=pool_counts,
                mean_train_letter_tokens=means,f1_calls_epoch=len(training)*g,f1_h_epoch=f1_h,
                likely_f1_h_epoch=.35*f1_h,validation_checks=checks,validation_calls=checks*2*len(lengths['val']),
                validation_h=val_h,noise_calls=4*len(noise_q),noise_h=noise_h,
                eval_calls=12*len(lengths['test']),eval_h=eval_h,likely_eval_h=.35*eval_h,
                warm_h=warm_h,optimizer_h=opt_h,totals=total,**pilot_timing)


if __name__ == '__main__':
    from binding import CONFIG
    census()
    result = estimate(read(CONFIG))
    save(HERE/'budget.json',result)
    print(result)
