"""F0 fitting, F1 fitting, validation, and fixed-input repeat-noise measurement."""
from collections import defaultdict
import json
import math
import random
import time

import numpy as np
import torch

from binding import DATA, HERE, ENCODERS, KINDS, atomic_path, baseline_jobs, digest, read, run_dir, save, tag, text_variant
from frame_data import manifest, pool, schedule
from frame_features import Features, inputs
from metrics import auc
from policy import Selector, KLGuard, grpo_step, budget_groups, sample, select, similarity_prior, warm_loss


def f1_config(cfg):
    # Omit explicit defaults so historical configs and checkpoint identities still match.
    return {k: v for k, v in cfg.items() if (k, v) not in (('f1_pools', 'mixed'), ('rank_input', True))}


def checkpoint_dirs(encoder,cfg):
    shared = {k:cfg[k] for k in ('seed','width','heads','layers','caption','alpha','tau','clue_scale',
                                  'warm_epochs','warm_lr','warm_batch')}
    shared.update(prior=cfg.get('prior', 'residual'), prior_learnable=cfg.get('prior_learnable', True),
                  warm_select=cfg.get('warm_select', ['gold', 'top8-eligible']))
    shared['budget_mode'] = cfg.get('budget_mode', 'per_clip')
    shared['text_variant'] = text_variant(cfg)
    if not cfg.get('rank_input', True):
        shared['rank_input'] = False
    # F0 identity includes only settings used by warmup.
    warm = run_dir(encoder)/'checkpoints'/('f0-'+tag(shared))
    f1_cfg = dict(f1_config(cfg), **shared)
    f1 = run_dir(encoder)/'checkpoints'/('f1-'+tag(f1_cfg))
    return warm,f1


def paths(encoder,cfg):
    warm,f1 = checkpoint_dirs(encoder,cfg)
    for p in (warm,f1):
        p.mkdir(exist_ok=True,parents=True)
    return warm,f1


def noise_dir(f1, cfg):
    return f1 if cfg.get('rank_input', True) else f1/'noise'


def checkpoint(dest, obj):
    with atomic_path(dest) as tmp:
        torch.save(obj,tmp)


def load(path,device):
    return torch.load(path,map_location=device,weights_only=True)


def prepare_model(encoder,cfg,device):
    torch.manual_seed(cfg['seed'])
    return Selector(ENCODERS[encoder][1],cfg).to(device)


class Dataset:
    def __init__(self, encoder, split, cfg, device):
        self.store = read(manifest(split))
        self.features = Features(encoder,split,cfg['caption'],text_variant(cfg))
        self.device = device

    def get(self, uid, kind):
        p = pool(self.store,uid,kind)
        return p,inputs(self.features,p,self.device)

    def uids(self):
        return list(self.store['entries'])


def groups_for(p, cfg):
    return budget_groups(p.clip_sizes(), cfg.get('budget_mode', 'per_clip'))


def target_loss(model,p,x,cfg):
    return warm_loss(model(**x), x['images']@x['question'],
                     torch.tensor(p.labels,dtype=torch.float32,device=x['images'].device), cfg, groups_for(p,cfg))


def clip_auc(labels, scores, clips):
    values = [auc(labels[g], scores[g]) for g, _ in clips]
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def precision_suffix(cfg):
    return '6/clip' if cfg.get('budget_mode', 'per_clip') == 'per_clip' else '48'


@torch.inference_mode()
def validate_warm(model, data, cfg, prior_val_loss=None):
    suffix = precision_suffix(cfg)
    metrics = ('hit@'+suffix, 'precision@'+suffix, 'auc/pool', 'auc/clip')
    results = {kind+'/'+name: defaultdict(list) for kind in (*KINDS, 'top8-eligible')
               for name in ('selector', 'encoder', 'uniform')}
    losses, reference = [], []
    model.eval()
    for u in data.uids():
        for kind in KINDS:
            p, x = data.get(u, kind)
            labels = np.asarray(p.labels)
            groups = groups_for(p, cfg)
            clips = budget_groups(p.clip_sizes(), 'per_clip')
            target = torch.as_tensor(labels, dtype=torch.float32, device=x['images'].device)
            sim = x['images'] @ x['question']
            logits = model(**x)
            losses.append(warm_loss(logits, sim, target, cfg, groups).item())
            if prior_val_loss is None:
                prior = similarity_prior(sim, (1-cfg['alpha']) / cfg['tau'])
                reference.append(warm_loss(prior, sim, target, cfg, groups).item())
            for name, score in [('selector', logits), ('encoder', sim), ('uniform', None)]:
                if score is None:
                    if suffix == '6/clip':
                        ids = p.v0()
                    else:
                        order = np.lexsort((p.paths, p.seconds))
                        ids = order[np.rint(np.linspace(0, len(labels)-1, groups[0][1])).astype(int)]
                    scores = np.zeros(len(labels))
                else:
                    ids = top_indices(score, p, cfg)
                    scores = score.cpu().numpy()
                chosen = labels[ids]
                values = (float(chosen.any()), float(chosen.mean()), auc(labels, scores),
                          clip_auc(labels, scores, clips))
                kinds = (kind, 'top8-eligible') if kind == 'top8' and labels.any() else (kind,)
                for cell in kinds:
                    for metric, value in zip(metrics, values):
                        if value is not None:
                            results[cell+'/'+name][metric].append(value)
    summary = {cell: {m: dict(mean=float(np.mean(row[m])) if row[m] else None, n=len(row[m]))
                      for m in metrics} for cell, row in results.items()}
    return summary, float(np.mean(losses)), (float(np.mean(reference)) if reference else prior_val_loss)


def frame_validation(model, data, cfg):
    return validate_warm(model, data, cfg)[0]


def selection_score(summary, cfg, method):
    pools = cfg.get('warm_select', ['gold', 'top8-eligible'])
    values = [summary[pool+'/'+method]['precision@'+precision_suffix(cfg)]['mean'] for pool in pools]
    if None in values:
        raise ValueError(f'No validation questions for one of the warm_select pools {pools}')
    return float(np.mean(values))


def warmup(encoder,cfg,device='cuda:0'):
    out,_ = paths(encoder,cfg)
    if (out/'complete.json').exists():
        return
    train,val = [Dataset(encoder,s,cfg,device) for s in ('train','val')]
    model = prepare_model(encoder,cfg,device)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['warm_lr'])
    best = -math.inf
    history = []
    prior_val_loss = None
    for epoch in range(cfg['warm_epochs'] + 1):
        started = time.monotonic()
        # Epoch zero evaluates the same train schedule that epoch one will use.
        order = schedule(train.uids(), cfg['seed'] + max(0, epoch-1))
        model.train(epoch > 0)
        train_losses = []
        with torch.set_grad_enabled(epoch > 0):
            for start in range(0, len(order), cfg['warm_batch']):
                batch = order[start:start+cfg['warm_batch']]
                if epoch:
                    opt.zero_grad(set_to_none=True)
                for u, k in batch:
                    loss = target_loss(model, *train.get(u,k), cfg)
                    train_losses.append(loss.detach())
                    if epoch:
                        (loss / len(batch)).backward()
                if epoch:
                    opt.step()
        train_loss = torch.stack(train_losses).mean().item()
        summary, val_loss, prior_val_loss = validate_warm(model, val, cfg, prior_val_loss)
        score = selection_score(summary, cfg, 'selector')
        encoder_score = selection_score(summary, cfg, 'encoder')
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, prior_val_loss=prior_val_loss,
                   selector_score=score, encoder_score=encoder_score, delta=score-encoder_score,
                   seconds=time.monotonic()-started)
        print(json.dumps(dict(row, val=summary), allow_nan=False), flush=True)
        row['metrics'] = summary
        history.append(row)
        save(out/'history.json', history)
        if score > best:
            best = score
            checkpoint(out/'best.pt', model.state_dict())
            save(out/'best.json', row)
    save(out/'complete.json',dict(epochs=cfg['warm_epochs'],best=best,sha=digest(out/'best.pt')))


def top_indices(scores,p,cfg):
    groups = groups_for(p,cfg)
    if cfg.get('budget_mode','per_clip') == 'per_clip':
        return select(scores,groups).tolist()
    # The archived encoder comparison breaks ties by timestamp then path.
    chronological = sorted(range(len(p.paths)),key=lambda i:(p.seconds[i],p.paths[i]))
    idx = torch.tensor(chronological,device=scores.device)
    return idx[select(scores[idx],groups)].tolist()


@torch.inference_mode()
def score_view(data,model,solver,kind,method,view,uids,commit,cfg):
    batch,details = [],[]
    def flush():
        for rec,(p,ids),row in zip(solver.evaluate(batch),details,batch,strict=True):
            baseline_jobs.validate(rec,row,view)
            rec.update(selected_paths=[p.paths[i] for i in sorted(ids)],
                       inclue_precision=sum(p.labels[i] for i in ids)/len(ids))
            commit(rec)
        batch.clear()
        details.clear()
    for u in uids:
        p,x = data.get(u,kind)
        if method=='even':
            ids = p.v0()
        else:
            scores = x['images']@x['question'] if method=='simtopk' else model(**x)
            ids = top_indices(scores,p,cfg)
        batch.append(p.choice(ids,view))
        details.append((p,ids))
        if len(batch)==4:
            flush()
    if batch:
        flush()


def rollout_step(model,opt,train,u,kind,solver,cfg,guard,step,deadzone):
    p,x = train.get(u,kind)
    device = x['images'].device
    gen = torch.Generator(device=device).manual_seed(cfg['seed']+step)
    with torch.no_grad():
        groups = groups_for(p,cfg)
        actions = sample(model(**x),cfg['group_size'],gen,groups)
    ordered = actions.tolist()
    rewards = solver.rewards([p.choice(a,'reward') for a in ordered])
    stats = grpo_step(model,opt,x,actions,torch.tensor(rewards,device=device),
                      torch.tensor(p.labels,dtype=torch.float32,device=device),cfg,deadzone,guard,groups)
    return dict(step=step,uid=u,pool=kind,draw_indices=ordered,rewards=rewards,stats=stats)


def noise(encoder,cfg,solver,phase):
    _,out = paths(encoder,cfg)
    train = Dataset(encoder,'train',cfg,'cpu')
    measure_noise(train,cfg,solver,phase,noise_dir(out, cfg))


def measure_noise(train,cfg,solver,phase,out):
    order = schedule(train.uids(),cfg['seed'],cfg.get('f1_pools', 'mixed'))[:cfg['noise_questions']]
    requests = []
    for i,(u,k) in enumerate(order):
        p,x = train.get(u,k)
        gen = torch.Generator().manual_seed(cfg['seed']+i)
        acts = sample(x['images']@x['question'],2,gen,groups_for(p,cfg))
        requests.extend((f'{i}/{j}',p.choice(a,'noise')) for j,a in enumerate(acts.tolist()))
    if phase == 'repeat':
        random.Random(1).shuffle(requests)
    values = {}
    for start in range(0,len(requests),4):
        batch = requests[start:start+4]
        for (key,_),v in zip(batch,solver.letters([r for _,r in batch]),strict=True):
            values[key] = v
    save(out/('noise-'+phase+'.json'),dict(adapter=solver.sha,values=values))
    if phase=='repeat':
        first = read(out/'noise-first.json')
        assert first['adapter'] == solver.sha
        def delta(scores,i):
            return scores[f'{i}/1']-scores[f'{i}/0']
        jitter = [abs(delta(first['values'],i)-delta(values,i)) for i in range(len(order))]
        median = float(np.median(jitter))
        save(out/'noise.json',dict(adapter=solver.sha,delta_jitter_median=median,
                                   delta_deadzone=min(.2,2*median),jitter=jitter))


def grpo(encoder,cfg,solver,device='cuda:0'):
    warm,out = paths(encoder,cfg)
    source = read(warm/'complete.json')['sha']
    assert digest(warm/'best.pt') == source
    dz = cfg['delta_deadzone']
    if dz=='auto':
        measurement = read(noise_dir(out, cfg)/'noise.json')
        assert measurement['adapter']==solver.sha
        dz = measurement['delta_deadzone']
    identity = dict(f0=source,solver=solver.sha,config=dict(f1_config(cfg),text_variant=text_variant(cfg)),deadzone=dz)
    if (out/'identity.json').exists():
        assert read(out/'identity.json')==identity
    save(out/'identity.json',identity)
    if (out/'complete.json').exists():
        return
    train,val = [Dataset(encoder,s,cfg,device) for s in ('train','val')]
    model = prepare_model(encoder,cfg,device)
    model.load_state_dict(load(warm/'best.pt',device))
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=0.)
    guard = KLGuard(cfg)
    start,best = 0,-math.inf
    latest = out/'latest.pt'
    if latest.exists():
        state = load(latest,device)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        guard.samples,guard.rollbacks = state['samples'],state['rollbacks']
        start,best = state['step'],state['best']
    order = [pair for e in range(cfg['epochs'])
             for pair in schedule(train.uids(),cfg['seed']+e,cfg.get('f1_pools', 'mixed'))]
    prefix = run_dir(encoder)
    for step,(u,k) in enumerate(order[start:],start+1):
        rec = rollout_step(model,opt,train,u,k,solver,cfg,guard,step,dz)
        save(prefix/'rollouts'/out.name/f'{step:06d}.json',rec)
        print(json.dumps(dict(step=step,**rec['stats'])),flush=True)
        if step%cfg['val_every']==0 or step==len(order):
            preds = []
            score_view(val,model,solver,'top8','fs','fs-top8',val.uids(),preds.append,cfg)
            score = float(np.mean([r['logp_gold'] for r in preds]))
            acc = float(np.mean([r['correct'] for r in preds]))
            save(prefix/'predictions'/out.name/'val'/f'{step}.json',preds)
            print(json.dumps(dict(step=step,val_accuracy=acc,val_mean_logp=score)),flush=True)
            if score>best:
                best = score
                checkpoint(out/'best.pt',model.state_dict())
                save(out/'best.json',dict(step=step,mean_logp=score,accuracy=acc))
        if step%100==0 or step%cfg['val_every']==0 or step==len(order):
            checkpoint(latest,dict(model=model.state_dict(),opt=opt.state_dict(),samples=guard.samples,
                                   rollbacks=guard.rollbacks,step=step,best=best))
    save(out/'complete.json',dict(best=best,sha=digest(out/'best.pt'),steps=len(order)))
