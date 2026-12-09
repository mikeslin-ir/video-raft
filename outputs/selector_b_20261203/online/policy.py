"""Selector objectives and allocation-dependent actions, in canonical retrieval order."""
from itertools import combinations
from statistics import mean
import torch
from paths_b import order, require
from selector import distribution, draw, greedy, pref_loss
from online.freeze import pinned_s3_result

SCALE = pinned_s3_result()['s']
DRAWS = tuple(f'draw{i}' for i in range(4))

def advantages(rewards):
    require(rewards.shape == (4,), 'Expected four fresh rewards')
    return (rewards - (rewards.sum() - rewards) / 3) / SCALE

def clipped_loss(ratio, advantage):
    return -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()

def kl(left, right):
    return (left.exp() * (left - right)).sum()

def stop_update(block_kl):
    return block_kl > .03

def pg(z, old, clue, t, menu, scores):
    _, pairs, current, _ = distribution(z, t)
    if not len(current):
        return z.sum()*0
    # Canonical packed triangular indices, including repeated actions.
    i,j = torch.tensor([menu[a] for a in DRAWS], device=z.device).T
    index = i*(2*len(z)-i-1)//2 + j-i-1
    require(torch.equal(pairs[:,index], torch.stack((i,j))), 'Invalid fresh pair')
    reward = z.new_tensor([scores[a]['gold_logp'] for a in DRAWS])
    return clipped_loss((current[index]-old[index]).exp(), advantages(reward)) + .02*kl(current,clue)

def preference_examples(menu, scores, matched, include_draws):
    distinct = {}
    for arm,pair in menu.items():
        if include_draws or arm not in DRAWS:
            key = tuple(pair)
            value = scores[arm]['gold_logp']
            require(key not in distinct or distinct[key] == value, 'Conflicting identical reward')
            distinct[key] = value
    items = [dict(pair=p, gold_logp=r) for p,r in distinct.items()]
    controlled = {tuple(menu[a]) for a in ('anchor','swap')} if matched else set()
    special, ordinary = [], []
    for a,b in combinations(items,2):
        if abs(a['gold_logp']-b['gold_logp']) > .11:
            target = special if {a['pair'],b['pair']} == controlled else ordinary
            target.append((a,b))
    return [group for group in (special,ordinary) if group]

def preference(z, groups):
    # Vectorized form of selector.pref_loss for a prescribed subset of comparisons.
    if not groups:
        return z.sum()*0
    losses = []
    for group in groups:
        if len(group) == 1:
            losses.append(pref_loss(z, group[0]))
            continue
        i,j = zip(*group)
        gap = z.new_tensor([a['gold_logp']-b['gold_logp'] for a,b in group])
        left = torch.tensor([s['pair'] for s in i], device=z.device)
        right = torch.tensor([s['pair'] for s in j], device=z.device)
        delta = z[left].sum(1)-z[right].sum(1)
        losses.append((((gap.abs()-.11)/.25).clamp(0,1) *
                       torch.nn.functional.softplus(-gap.sign()*delta)).mean())
    return torch.stack(losses).mean()

def diagnostics(logits, t):
    overlaps, unique = [], []
    for z in logits.values():
        _,_,lm,inclusion = distribution(z,t)
        pair = greedy(z,torch.arange(len(z)))
        overlaps.append(inclusion[pair].sum().item())
        unique.append((-torch.expm1(4*torch.log1p(-lm.exp().clamp(max=1)))).sum().item())
    return dict(T=t, expected_overlap=mean(overlaps), expected_distinct=mean(unique))

def draw_menus(block, logits, t, rng):
    return {u:dict(zip(DRAWS,draw(logits[u],t,4,rng).tolist())) for u in block['uids']}

def alternatives(uid, row, z, probe):
    ranking = greedy(z,torch.arange(len(z)),len(z)).tolist()
    anchor = [0,1] if probe['anchor']=='retrieval' else sorted(ranking[:2])
    keep = anchor[probe['retain_rank']]
    candidates = [j for j in ranking if j not in anchor]
    if probe['challenger']=='missed clue':
        clues = set(row['gold']).intersection(candidates)
        if clues:
            candidates = sorted(clues,key=lambda j:order('swap',f'{uid}/{j}'))
    require(candidates, 'Allocated probe has no challenger')
    return anchor,keep,[sorted([keep,j]) for j in candidates]

def retained_signature(view, cid):
    slot = view['clips'].index(cid)
    first = sum(view['counts'][:slot])
    return (slot, view['indices'][slot], view['grids'][first:first+view['counts'][slot]])

def select_swap(anchor_view, retained, candidates, render):
    base = retained_signature(anchor_view, retained)
    for pair in candidates:
        if retained_signature(render(pair),retained) == base:
            return pair,True
    return candidates[0],False
