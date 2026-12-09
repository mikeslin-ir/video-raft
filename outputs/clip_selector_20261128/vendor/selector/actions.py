"""Ordered PL actions and unordered one/two-clip edits. Solver sets are rank sorted."""
from dataclasses import dataclass
from itertools import combinations
import math
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Action:
    source: str
    picks: tuple
    removed: tuple = ()
    inserted: tuple = ()

    @property
    def selected(self):
        return tuple(sorted(self.picks))


def pl_logp(scores, orders):
    """Exact joint likelihood of ordered draws under sampling without replacement."""
    orders = torch.as_tensor(orders, dtype=torch.long)
    available = torch.ones(len(orders), len(scores), dtype=torch.bool)
    total = scores.new_zeros(len(orders))
    for choice in orders.T:
        total = total + scores[choice] - scores.masked_fill(~available, -torch.inf).logsumexp(-1)
        available = available.scatter(1, choice[:,None], False)
    return total


def unordered(scores, indices):
    paths = [indices] if len(indices) == 1 else [indices, indices[::-1]]
    return pl_logp(scores, paths).logsumexp(0)


def edit_logp(scores, out, inside, budget=8):
    return (unordered(-scores[:budget], out) +
            unordered(scores[budget:], tuple(i-budget for i in inside)) - math.log(2))


def draw(scores, k):
    # Gumbel top-k yields the ordered Plackett–Luce sample, including at extreme logits.
    return tuple((scores - torch.empty_like(scores).exponential_().log()).topk(k).indices.tolist())


def rollout(scores, arm, budget=8):
    base = tuple(range(budget))
    anchor = Action('anchor',base)
    if arm == 'C':
        result = [anchor]
        for _ in range(7):
            k = int(torch.randint(1,3,()).item())
            out = draw(-scores[:budget],k)
            inside = tuple(budget+i for i in draw(scores[budget:],k))
            result.append(Action('swap',tuple(sorted(set(base).difference(out).union(inside))),out,inside))
        return result
    if arm not in 'ABD':
        raise ValueError(arm)
    actions = [Action('policy',draw(scores,budget)) for _ in range(6)]
    actions.append(anchor if arm != 'A' else Action('uniform',draw(torch.zeros_like(scores),budget)))
    return actions + [Action('uniform',draw(torch.zeros_like(scores),budget))]


def trainable(actions):
    return [i for i,a in enumerate(actions) if a.source != 'anchor']


def logps(scores, actions):
    if actions[0].source == 'swap':
        return torch.stack([edit_logp(scores,a.removed,a.inserted) for a in actions])
    return pl_logp(scores,[a.picks for a in actions])


def proposal_weights(old, actions, n):
    uniform = sum(a.source == 'uniform' for a in actions)
    if not uniform:
        return torch.ones_like(old)
    f = uniform / len(actions)
    k = len(actions[0].picks)
    log_u = math.lgamma(n-k+1) - math.lgamma(n+1)
    log_q = torch.logaddexp(old + math.log1p(-f), old.new_tensor(math.log(f)+log_u))
    return (old-log_q).exp()


def select(scores, arm, budget=8):
    if arm != 'C':
        return tuple(sorted(scores.argsort(descending=True,stable=True)[:budget].tolist()))
    chosen = set(range(budget))
    low = scores[:budget].argsort(stable=True)[:2].tolist()
    high = scores[budget:].argsort(descending=True,stable=True)[:2].tolist()
    for i,j in zip(low,high):
        j += budget
        if scores[j] <= scores[i]:
            break
        chosen.remove(i)
        chosen.add(j)
    return tuple(sorted(chosen))


def credit_loss(scores, actions, correctness):
    pairs = []
    for i,j in combinations(range(len(actions)),2):
        if correctness[i] == correctness[j]:
            continue
        good,bad = (i,j) if correctness[i] else (j,i)
        win,lose = set(actions[good].picks),set(actions[bad].picks)
        added, removed = sorted(win-lose),sorted(lose-win)
        if 1 <= len(added) <= 2:
            pairs.append(F.softplus(scores[removed][None,:] - scores[added][:,None]).mean())
    return torch.stack(pairs).mean() if pairs else scores.new_zeros(())


def advantages(rewards, std_floor):
    return (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(std_floor)


def group_loss(scores, group, cfg):
    rewards,actions,correct,old,ref,weights = group
    idx = trainable(actions)
    adv = (torch.zeros_like(rewards) if rewards.max() == rewards.min() else
           advantages(rewards, cfg['adv_std_floor']))[idx]
    current = logps(scores,[actions[i] for i in idx])
    ratio = (current-old).exp()
    surrogate = torch.minimum(ratio*adv, ratio.clamp(1-cfg['ppo_eps'],1+cfg['ppo_eps'])*adv)
    # Importance-weighted action entropy and nonnegative KL(pi || reference).
    # exp(ref-current)-1+(current-ref) integrates to KL under pi.
    mass = weights*ratio
    kl = (mass*((ref-current).expm1() + (current-ref))).mean()
    entropy = -(mass*current).mean()
    loss = -(weights*surrogate).mean() + cfg['kl_beta']*kl - cfg['entropy']*entropy
    return loss + cfg['clip_credit']*credit_loss(scores,actions,correct), entropy, kl
