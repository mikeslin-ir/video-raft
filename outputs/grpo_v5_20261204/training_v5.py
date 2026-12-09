"""Two-pass on-policy updates with chunk snapshots and transactional resume."""
import copy
from statistics import mean, median
import torch

from v5_common import (ROOT, SMOKE_STAGE, atomic, check, features, key, read, replace_json, rotations, seed, sha,
                       shuffled, signed, split, train_features, verified)
from policy_v5 import (DEFAULT_PROPOSAL, PairPolicy, advantages, exploration, finite, kl, mixture,
                       next_proposal, objective, reward, snapshot_check)


def batches(items, size):
    for offset in range(0, len(items), size):
        yield items[offset:offset+size]


def setup():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = PairPolicy().eval()
    groups = {}
    for name, param in model.named_parameters():
        lr = 1e-5 if name in ('siglip', 'qwen') else 1e-4
        decay = .01 if param.ndim >= 2 else 0.
        groups.setdefault((lr, decay), []).append(param)
    optimizer = torch.optim.AdamW([dict(params=params, lr=lr/8, target_lr=lr, weight_decay=decay,
                                        accepted=0, metric=(lr==1e-5)) for (lr,decay),params in groups.items()])
    return model, optimizer


def draws(p, epoch, u):
    rng = torch.Generator().manual_seed(seed('draws', epoch, u))
    return torch.multinomial(p, 8, replacement=True, generator=rng)


def save_state(path, model, opt, fit, proposal=DEFAULT_PROPOSAL, lr_repair_epoch=0):
    payload = dict(weights=model.state_dict(), optimizer=opt.state_dict(), fit=fit,
                   proposal=proposal, lr_repair_epoch=lr_repair_epoch)
    if not path.with_suffix('.json').exists():
        atomic(path, lambda f: torch.save(payload, f))
    signed(path.with_suffix('.json'), dict(sha256=sha(path), fit=key(fit)))
    return path


def restore(path, model, opt=None):
    receipt = verified(path.with_suffix('.json'))
    check(sha(path)==receipt['sha256'], 'Checkpoint drift')
    state = torch.load(path, weights_only=True, map_location='cpu')
    check(key(state['fit'])==receipt['fit'], 'Fit drift')
    model.load_state_dict(state['weights'])
    if opt is not None:
        opt.load_state_dict(state['optimizer'])
    return state


def event(root, record):
    path = root/'repairs.json'
    entries = read(path) if path.exists() else []
    if record not in entries:
        replace_json(path, [*entries, record])


def check_step(model, opt, saved, divergence, log):
    finite(divergence)
    if divergence <= .03:
        return True
    model.load_state_dict(saved[0])
    opt.load_state_dict(copy.deepcopy(saved[1]))
    for group in opt.param_groups:
        group['lr'] /= 2
        group['target_lr'] /= 2
    log(dict(action='restore_and_retry', snapshot_to_current_kl=divergence, lr=opt.param_groups[0]['lr']))
    return False


@torch.no_grad()
def rollout(model, chunk, epoch, proposal=DEFAULT_PROPOSAL):
    frozen, menus = {}, {}
    for u in chunk:
        f = features(u)
        scores, prior, pairs = model(f)
        live = f['valid'].any(1)
        rank, s1 = f['rank'][live], f['s1'][live]
        noise = exploration(pairs, rank, s1, proposal)
        initial_noise = noise if proposal==DEFAULT_PROPOSAL else exploration(pairs, rank, s1)
        p = mixture(scores, noise, proposal)
        idx = draws(p, epoch, u)
        greedy = int(scores.argmax())
        actions = [*idx.tolist(), greedy]
        frozen[u] = dict(p=p.clone(), noise=noise, proposal=proposal, initial=mixture(prior, initial_noise), indices=idx,
                         greedy=greedy, s1=int(prior.argmax()), pairs=pairs)
        menus[u] = {f'p{j}':pairs[j].tolist() for j in dict.fromkeys(actions)}
    return frozen, menus


def update(model, opt, chunk, frozen, epoch, block, root):
    rows = split()[2]
    metrics = []
    # Recompute all action probabilities at the actual optimization entry point.
    with torch.no_grad():
        for u in chunk:
            z, _, pairs = model(features(u))
            check(torch.equal(pairs, frozen[u]['pairs']), 'Snapshot pair ID drift')
            snapshot_check(mixture(z, frozen[u]['noise'], frozen[u]['proposal'])/frozen[u]['p'])
    for turn in range(2):
        for batch_no, batch in enumerate(batches(shuffled(chunk, 'ppo', epoch, block, turn), 64)):
            attempt = 0
            while True:
                for group in opt.param_groups:
                    group['lr'] = group['target_lr']*min(group['accepted']+1, 8)/8
                saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
                opt.zero_grad(set_to_none=True)
                pg, penalties, ratios = [], [], []
                for u in batch:
                    rec = frozen[u]
                    p = mixture(model(features(u))[0], rec['noise'], rec['proposal'])
                    if turn == batch_no == attempt == 0:
                        snapshot_check(p.detach()/rec['p'])
                    loss, policy, penalty, r = objective(p, rec['initial'], rec['p'], rec['indices'], rec['adv'])
                    (loss/len(batch)).backward()
                    pg.append(policy.item())
                    penalties.append(penalty.item())
                    ratios.append(r.detach())
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                for param in model.parameters():
                    finite(param)
                    for v in opt.state[param].values():
                        finite(v)
                with torch.no_grad():
                    divergences, reverse_kl, entropy, changes, hits = [], [], [], [], []
                    init_kl, residual_std, margins = [], [], []
                    for u in chunk:
                        rec = frozen[u]
                        z, prior, pairs = model(features(u))
                        p = mixture(z, rec['noise'], rec['proposal'])
                        init_kl.append(kl(p, rec['initial']).item())
                        residual_std.append((z-prior).std(unbiased=False).item())
                        if len(prior)>1:
                            best, runner_up = prior.topk(2).values
                            margins.append(float(best-runner_up))
                        greedy = int(z.argmax())
                        divergences.append(kl(rec['p'], p).item())
                        reverse_kl.append(kl(p, rec['p']).item())
                        entropy.append(float(-(p*p.log()).sum()))
                        changes.append(greedy != rec['s1'])
                        if rows[u]['gold']:
                            hits.append(bool(set(rows[u]['gold']).intersection(pairs[greedy].tolist())))
                divergence = mean(divergences)
                def log(record):
                    event(root, dict(epoch=epoch, block=block, ppo_pass=turn, batch=batch_no,
                                     attempt=attempt, **record))
                if check_step(model, opt, saved, divergence, log):
                    for group in opt.param_groups:
                        group['accepted'] += 1
                    break
                attempt += 1
            r = torch.cat(ratios)
            adv = torch.cat([frozen[u]['adv'] for u in batch])
            metric = dict(epoch=epoch, block=block, ppo_pass=turn, batch=batch_no, questions=len(batch),
                          pg_loss=mean(pg), kl_to_init=mean(penalties), kl_snapshot_to_current=divergence, kl_to_snapshot=mean(reverse_kl),
                          ratio_mean=float(r.mean()), ratio_min=float(r.min()), ratio_max=float(r.max()),
                          clip_fraction=float(((r<.8)|(r>1.2)).double().mean()), grad_norm_preclip=float(norm),
                          mean_advantage=float(adv.mean()), positive_fraction=float((adv>0).double().mean()),
                          raw_draw_minus_greedy=mean(mean(frozen[u]['raw']) for u in batch),
                          tanh_saturation_fraction=mean(frozen[u]['saturation'] for u in batch),
                          shift_sign_agreement=mean(frozen[u]['sign_agreement'] for u in batch),
                          shift_advantage_sign_agreement=mean(frozen[u]['advantage_agreement'] for u in batch),
                          shift_gain_sign_agreement=mean(frozen[u]['gain_agreement'] for u in batch),
                          draw_reward=mean(mean(frozen[u]['rewards']) for u in batch),
                          greedy_reward=mean(frozen[u]['baseline'] for u in batch),
                          distinct_pairs=mean(len(frozen[u]['indices'].unique()) for u in batch),
                          entropy=mean(entropy), greedy_changed_vs_s1=mean(changes),
                          chunk_kl_to_init=mean(init_kl), residual_pair_score_std=mean(residual_std),
                          median_s1_pair_margin=median(margins) if margins else None,
                          clue_hit_at_2=mean(hits) if hits else None, clue_eligible=len(hits),
                          lr=max(g['lr'] for g in opt.param_groups), metric_lr=opt.param_groups[0]['lr'])
            finite(*[v for v in metric.values() if v is not None])
            signed(root/f'e{epoch}-b{block:02}'/'updates'/f'p{turn}-b{batch_no}.json', metric)
            metrics.append(metric)
            print('update', metric, flush=True)
    return metrics


def score_draws(rec, outputs, shifts, gold):
    """Use identical rotations for all actions and retain duplicate sampled rewards."""
    rewards = {a:reward(v, shifts, gold)[0] for a,v in outputs.items()}
    rec['baseline'] = rewards[f"p{rec['greedy']}"]
    rec['rewards'] = [rewards[f'p{i}'] for i in rec['indices'].tolist()]
    rec['adv'] = advantages(rec['rewards'], rec['baseline'])
    rec['raw'] = [r-rec['baseline'] for r in rec['rewards']]
    shift_rewards = {a:[reward([v],[k],gold)[0] for v,k in zip(values,shifts,strict=True)]
                     for a,values in outputs.items()}
    actions = [*rec['indices'].tolist(),rec['greedy']]
    values = torch.tensor([shift_rewards[f'p{i}'] for i in actions], dtype=torch.double)
    signs = values.sign()
    gain = (values[:-1]-values[-1]).sign()
    rec['sign_agreement'] = (signs[:,0]==signs[:,1]).double().mean().item()
    rec['gain_agreement'] = (gain[:,0]==gain[:,1]).double().mean().item()
    shift_adv = [advantages(column[:-1],column[-1]).sign() for column in values.T]
    rec['advantage_agreement'] = (shift_adv[0]==shift_adv[1]).double().mean().item()
    rec['saturation'] = mean(abs(rewards[f'p{i}']) >= .95 for i in actions)


def repair_chunk(opt, proposal, lr_repair_epoch, epoch, block, distinct, last, root):
    following = next_proposal(distinct)
    if following != proposal:
        event(root, dict(epoch=epoch, block=block, action='change_exploration', distinct_pairs=distinct,
                         previous=list(proposal), proposal=list(following)))
    past_warmup = epoch>1 or (epoch==1 and block>=2)
    if (past_warmup and lr_repair_epoch!=epoch and
            last['greedy_changed_vs_s1']<.01 and last['chunk_kl_to_init']<1e-3):
        rates = []
        for group in opt.param_groups:
            if not group['metric']:
                before = group['target_lr']
                group['target_lr'] = min(3*before, 1e-3)
                group['lr'] *= group['target_lr']/before
                rates.append([before,group['target_lr']])
        event(root, dict(epoch=epoch, block=block, action='increase_non_metric_lr', rates=rates,
                         greedy_changed_vs_s1=last['greedy_changed_vs_s1'], kl_to_init=last['chunk_kl_to_init']))
        lr_repair_epoch = epoch
    return following, lr_repair_epoch


def train(cards, smoke=False, validate=None):
    from reader_v5 import acquire, train_render
    model, opt = setup()
    root = ROOT/(SMOKE_STAGE if smoke else 'train')
    root.mkdir(exist_ok=True, parents=True)
    if not (root/'repairs.json').exists():
        replace_json(root/'repairs.json', [])
    _, fit = train_features()
    proposal, lr_repair_epoch = DEFAULT_PROPOSAL, 0
    save_state(root/'epoch0.pt', model, opt, fit)
    if validate:
        validate(0,cards)
    for epoch in range(1, 2 if smoke else 3):
        checkpoint = root/f'epoch{epoch}.pt'
        if checkpoint.with_suffix('.json').exists():
            state = restore(checkpoint, model, opt)
            check(state['fit'] == fit, 'Resumed epoch fit drift')
            proposal, lr_repair_epoch = state['proposal'], state['lr_repair_epoch']
            if validate:
                validate(epoch,cards)
            else:
                curves(root)
            continue
        order = shuffled(split()[0], 'epoch', epoch)
        if smoke:
            order = order[:16]
        for block, chunk in enumerate(batches(order, 256)):
            stage = f'{root.name}/e{epoch}-b{block:02}'
            folder = ROOT/stage
            output = folder/'complete.pt'
            if output.with_suffix('.json').exists():
                state = restore(output, model, opt)
                proposal, lr_repair_epoch = state['proposal'], state['lr_repair_epoch']
                continue
            try:
                frozen, menus = rollout(model, chunk, epoch, proposal)
                schedule = {u:rotations(u, epoch, split()[2][u]['n']) for u in chunk}
                signed(folder/'snapshot.json', dict(epoch=epoch, proposal=list(proposal), order=chunk,
                       draws={u:rec['indices'].tolist() for u,rec in frozen.items()},
                       probabilities={u:rec['p'].tolist() for u,rec in frozen.items()}, shifts=schedule))
                plan = train_render(menus)
                result = acquire(stage, plan, schedule, cards)
                for u, rec in frozen.items():
                    row = plan['questions'][u]['row']
                    gold = sorted(row['options']).index(row['answer'])
                    score_draws(rec,result[u],schedule[u],gold)
                timing = verified(folder/'reader-time.json')
                new = timing['new']
                wins = sum(sum(x>0 for x in r['raw']) for r in frozen.values())
                hours = timing['worker_seconds']/3600
                unique_wins = sum(len({int(i) for i,gain in zip(r['indices'],r['raw']) if gain>0})
                                  for r in frozen.values())
                signed(folder/'rollout-metrics.json', dict(above_greedy_wins=wins, new_unique_requests=new,
                       reader_hours=hours, wins_per_unique_reader_hour=wins/hours if hours else None,
                       unique_winning_pairs=unique_wins, unique_wins_per_reader_hour=unique_wins/hours if hours else None,
                       entropy=mean(float(-(r['p']*r['p'].log()).sum()) for r in frozen.values()),
                       raw_draw_minus_greedy={u:r['raw'] for u,r in frozen.items()}))
                metrics = update(model, opt, chunk, frozen, epoch, block, root)
                signed(folder/'updates.json', metrics)
                distinct = mean(len(rec['indices'].unique()) for rec in frozen.values())
                proposal, lr_repair_epoch = repair_chunk(opt, proposal, lr_repair_epoch, epoch, block,
                                                         distinct, metrics[-1], root)
                save_state(output, model, opt, fit, proposal, lr_repair_epoch)
            except (ValueError, FloatingPointError, RuntimeError) as error:
                event(root, dict(epoch=epoch, block=block, action='stop', reason=str(error)))
                raise
        save_state(root/f'epoch{epoch}.pt', model, opt, fit, proposal, lr_repair_epoch)
        if validate:
            validate(epoch,cards)
        else:
            curves(root)


def plot(path, rows, fields, columns, xlabel, start):
    from PIL import Image, ImageDraw, ImageFont
    import math
    width, height = 360, 208
    canvas = Image.new('RGB',(columns*width,math.ceil(len(fields)/columns)*height),'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf',13)
    for idx, field in enumerate(fields):
        x, y = idx%columns*width, idx//columns*height
        left, right, top, bottom = x+74, x+width-18, y+35, y+height-42
        draw.text((x+12,y+6),field.replace('_',' '),fill='#172b4d',font=font)
        points = [(i,r[field]) for i,r in enumerate(rows) if r[field] is not None]
        if not points:
            continue
        low, high = min(v for _,v in points), max(v for _,v in points)
        if low==high:
            delta = abs(low)*.025 or .01
            low,high = low-delta,high+delta
        for fraction in (0,.5,1):
            level = top+fraction*(bottom-top)
            draw.line((left,level,right,level),fill='#dce1e8')
            draw.text((left-5,level),f'{high-fraction*(high-low):.3g}',fill='#303d50',anchor='rm',font=font)
        xy=[(left+i*(right-left)/max(1,len(rows)-1),bottom-(v-low)*(bottom-top)/(high-low)) for i,v in points]
        if len(xy)>1:
            draw.line(xy,fill='#2167a2',width=2)
        if len(xy)<=3:
            for a,b in xy:
                draw.ellipse((a-3,b-3,a+3,b+3),fill='#2167a2')
        draw.text((left,bottom+5),str(start),fill='#303d50',font=font)
        draw.text((right,bottom+5),str(start+len(rows)-1),anchor='rt',fill='#303d50',font=font)
        draw.text(((left+right)/2,bottom+12),xlabel,anchor='mt',fill='#303d50',font=font)
    atomic(path, lambda f: canvas.save(f,format='PNG'))


def curves(root, validation=None):
    rows = [row for path in sorted(root.glob('e*-b*/updates.json')) for row in verified(path)]
    if rows:
        fields = ['pg_loss','kl_to_init','kl_snapshot_to_current','kl_to_snapshot','ratio_mean','ratio_min',
                  'ratio_max','clip_fraction','grad_norm_preclip','mean_advantage','positive_fraction',
                  'draw_reward','greedy_reward','distinct_pairs','entropy','greedy_changed_vs_s1','clue_hit_at_2']
        plot(root/'training-curves.png', rows, fields, 3, 'Accepted update', 1)
    if validation:
        fields = ['correct','fixes','breaks']
        plot(root/'validation-curves.png', validation, fields, 3, 'Epoch', 0)
        for name in validation[0]['splits']:
            plot(root/f'{name}-curves.png', [r['splits'][name] for r in validation], fields, 3, 'Epoch', 0)
