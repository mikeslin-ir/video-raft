"""Selector32 updates on the new split, checkpointed after each policy batch."""
import copy
from collections import Counter
import math
from statistics import mean
import torch

from envstudy import ART, ROOT, questions as questions_for, read, save
from reward import balanced, gold_histograms, Request, reward
from actions import rollout, select, trainable, logps, group_loss, proposal_weights
from features32 import Data
from warm import Policy, checkpoint, warm_dir
from epoch_queries import smoke_uids, prepared_vectors

def adapter_path(cfg):
    return str((ROOT / cfg['reward_adapter']).resolve())


def trained_model(data, cfg, arm, seed):
    torch.manual_seed(seed)
    model = Policy(data.q.size(1),cfg['width'])
    if arm != 'D':
        ck = torch.load(warm_dir(seed,cfg['K'])/'best.pt',weights_only=True,map_location='cpu')
        if (ck['K'],ck['seed'],ck['width']) != (cfg['K'],seed,cfg['width']):
            raise ValueError('Incompatible warm checkpoint')
        model.load_state_dict(ck['state'])
    return model


@torch.no_grad()
def selected_sets(model, data, arm, indices=None):
    """Inference consumes only numerical inputs, candidate IDs and UIDs."""
    chosen = {}
    model.eval()
    if indices is None:
        indices = range(len(data.uids))
    for ix in torch.as_tensor(list(indices)).split(32):
        scores = model(*data.inputs(ix))
        for i,s in zip(ix.tolist(),scores):
            ids = data.ids[i]
            chosen[data.uids[i]] = tuple(ids[j] for j in select(s[:len(ids)],arm))
    return chosen


KINDS = ('policy', 'uniform', 'swap', 'anchor')


def signal_totals(batch, has_gold, deltas, std_floor, deadzone):
    totals = Counter(groups=len(batch), rollouts=len(deltas),
                     zeroed=sum(0 < abs(d) < deadzone for d in deltas))
    for (rewards, actions, correct, *_), gold in zip(batch, has_gold, strict=True):
        policy_correct = {correct[j] for j in trainable(actions) if actions[j].source in ('policy', 'swap')}
        totals['mixed'] += len(policy_correct) == 2
        if rewards.min() == rewards.max():
            totals['ties'] += 1
            totals['informative'] += std_floor == 0
            continue
        std = rewards.std(unbiased=False)
        totals['informative'] += int(std >= std_floor)
        centered = (rewards - rewards.mean()).abs()
        mass = (centered / std.clamp_min(std_floor)).sum().item()
        totals['adv_mass'] += mass
        if not gold:
            totals['no_gold_mass'] += mass
        for action, value in zip(actions, centered.tolist(), strict=True):
            totals[action.source] += value
    return totals


def signal_summary(totals):
    mass = sum(totals[k] for k in KINDS)
    ties = totals['ties'] / totals['groups']
    return dict(informative_fraction=totals['informative'] / totals['groups'],
                tie_fraction=ties, zero_variance_fraction=ties,
                policy_mixed_fraction=totals['mixed'] / totals['groups'],
                advantage_mass_share={k: totals[k] / mass if mass else 0. for k in KINDS},
                no_gold_mass_share=totals['no_gold_mass'] / totals['adv_mass'] if totals['adv_mass'] else 0.,
                deadzone_zeroed_fraction=totals['zeroed'] / totals['rollouts'])


def collect(model, reference, data, ix, arm, orders, questions, cache, cfg, run_totals=None):
    groups, requests, offsets = [],[],[]
    samples, unique = 0,0
    
    with torch.no_grad():
        inputs = data.inputs(ix)
        old_scores, ref_scores = model(*inputs), reference(*inputs)
        for i,old,ref in zip(ix.tolist(),old_scores,ref_scores):
            uid,ids = data.uids[i],data.ids[i]
            q = questions[uid]
            path = adapter_path(cfg)
            order = orders[uid]
            base = Request('train',uid,order,ids[:8],path)
            offsets.append(len(requests))
            requests.append(base)
            old,ref = old[:len(ids)],ref[:len(ids)]
            actions = rollout(old,arm)
            selected = [tuple(ids[j] for j in a.selected) for a in actions]
            samples += len(selected)
            unique += len(set(selected))
            requests.extend(Request('train',uid,order,s,path) for s in selected)
            active = [actions[j] for j in trainable(actions)]
            oldp = logps(old,active)
            groups.append((actions,oldp,logps(ref,active),proposal_weights(oldp,active,len(ids))))
    dists = cache.fetch(requests)
    batch,all_rewards,corrects,deltas,hits = [],[],[],[],[]
    for i,start,(actions,old,ref,weights) in zip(ix.tolist(),offsets,groups):
        uid = data.uids[i]
        order = orders[uid]
        answer = chr(65+order.index(questions[uid]['answer']))
        h = [bool(data.gold[i,list(a.picks)].any()) for a in actions]
        values = [reward(d,dists[start],answer,hit,cfg['recall_bonus'],cfg['delta_deadzone'])
                  for d,hit in zip(dists[start+1:start+9],h)]
        r,c,delta = zip(*values)
        batch.append((torch.tensor(r),actions,c,old,ref,weights))
        all_rewards.extend(r)
        corrects.extend(c)
        deltas.extend(delta)
        hits.extend(h)
    totals = signal_totals(batch, data.gold[ix].any(dim=1).tolist(), deltas,
                           cfg['adv_std_floor'], cfg['delta_deadzone'])
    if run_totals is not None:
        run_totals.update(totals)
    stats = dict(reward=mean(all_rewards),accuracy=mean(corrects),mean_delta=mean(deltas),
                 sampled_gold_hit=mean(hits),unique_sets=unique,rollout_sets=samples,
                 **signal_summary(totals))
    return batch,stats


def lr_fraction(step,total):
    warmup = max(1,math.ceil(.05*total))
    if step < warmup:
        return (step+1)/warmup
    return .5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))


def optimize(model, opt, data, ix, batch, step, total, cfg):
    for group in opt.param_groups:
        group['lr'] = cfg['lr']*lr_fraction(step,total)
    for _ in range(cfg['inner_passes']):
        scores = model(*data.inputs(ix))
        terms = [group_loss(s[:len(data.ids[i])],g,cfg) for i,s,g in zip(ix.tolist(),scores,batch)]
        loss = torch.stack([v[0] for v in terms]).mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite GRPO loss')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    entropy = mean(v[1].detach().item() for v in terms)
    kl = mean(v[2].detach().item() for v in terms)
    return dict(entropy=entropy,kl=kl,lr=opt.param_groups[0]['lr'])


def validate(model,data,arm,cache,cfg):
    ids_by_uid = selected_sets(model,data,arm)
    questions = questions_for('val')
    requests = []
    for i,(uid,ids) in enumerate(ids_by_uid.items()):
        order = ''.join(sorted(questions[uid]['options']))
        for clips in (data.ids[i][:8],ids):
            requests.append(Request('val',uid,order,clips,adapter_path(cfg)))
    results = cache.fetch(requests)
    grammar = cache.fetch(requests[1::2], 'grammar', bypass=True)
    rows = []
    for i,(uid,ids) in enumerate(ids_by_uid.items()):
        hit = bool(set(ids).intersection(questions[uid]['gold_evidence_ids']))
        r,c,d = reward(results[2*i+1],results[2*i],questions[uid]['answer'],hit,
                       cfg['recall_bonus'],cfg['delta_deadzone'])
        rows.append((r,c,grammar[i]['prediction']==questions[uid]['answer'],hit,d))
    base_correct = [max(d,key=d.get)==questions[uid]['answer'] for uid,d in zip(ids_by_uid,results[::2])]
    return dict(retriever_accuracy=mean(base_correct),retriever_dense_reward=mean(base_correct),
                **dict(zip(('dense_reward','letter_accuracy','grammar_accuracy','gold_hit','mean_delta'),map(mean,zip(*rows)))),n=len(rows))




def schedule(data,cfg,epoch,smoke):
    seed = cfg['seed'] + epoch
    indices = ([data.uids.index(u) for u in smoke_uids()] if smoke else range(len(data.uids)))
    shuffled = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed))
    ids = torch.as_tensor(indices)[shuffled]
    # Count the 500-step cadence in question groups. End batches exactly on each boundary.
    return [ix for window in ids.split(cfg['val_every']) for ix in window.split(4 if smoke else cfg['batch_questions'])]


def fit(out,cfg,cache,smoke=False,stop_after=None):
    train,val = Data('train'), Data('val')
    seed,arm = cfg['seed'],cfg['arm']
    model = trained_model(train,cfg,arm,seed)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
    latest = out/'latest.pt'
    step,seen,best = 0,0,-math.inf
    if latest.is_file():
        ck = torch.load(latest,weights_only=True,map_location='cpu')
        model.load_state_dict(ck['state'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        step,seen,best = ck['step'],ck['seen'],ck['best']
    rows = questions_for('train')
    cursor = 0
    for e in range(cfg['epochs']):
        batches = schedule(train,cfg,e,smoke)
        if cursor+len(batches)<=step:
            cursor+=len(batches)
            continue
        orders = balanced(rows,seed+e)
        save(out/f'permutations-{e}.json',orders)
        histogram = gold_histograms(rows,orders)
        save(out/f'gold-histograms-{e}.json',histogram)
        print('Gold positions, epoch',e,histogram,flush=True)
        idx = torch.cat(batches)
        train.q[idx] = prepared_vectors([train.uids[i] for i in idx.tolist()],orders,seed+e,smoke)
        in_epoch = 0
        for b,ix in enumerate(batches):
            cursor += 1
            in_epoch += len(ix)
            if cursor<=step:
                continue
            model.train()
            groups,stats = collect(model,reference,train,ix,arm,orders,rows,cache,cfg)
            stats.update(optimize(model,opt,train,ix,groups,cursor-1,len(batches)*cfg['epochs'],cfg))
            seen += len(ix)
            stats.update(batch=cursor,questions=seen)
            if in_epoch%cfg['val_every']==0 or b+1==len(batches):
                metrics = validate(model,val,arm,cache,cfg)
                stats['validation'] = metrics
                if metrics['dense_reward']>best:
                    best = metrics['dense_reward']
                    checkpoint(out/'best.pt',model,batch=cursor,questions=seen,metrics=metrics)
            save(out/'steps'/f'{cursor:05}.json',stats)
            checkpoint(latest,model,opt=opt.state_dict(),rng=torch.get_rng_state(),step=cursor,seen=seen,best=best)
            print('GRPO',cursor,seen,stats.get('validation',stats['reward']),flush=True)
            if cursor==stop_after:
                return
    save(out/'fit.json',dict(steps=cursor,questions=seen,best=best))
