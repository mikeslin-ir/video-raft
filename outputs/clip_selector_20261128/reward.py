from collections import Counter, defaultdict
from dataclasses import dataclass
import random

def balanced(questions, seed):
    rng = random.Random(seed)
    uids = sorted(questions)
    rng.shuffle(uids)
    uids.sort(key=lambda u: len(questions[u]['options']))
    by_size, orders = defaultdict(Counter), {}
    for uid in uids:
        row = questions[uid]
        labels = sorted(row['options'])
        counts = by_size[len(labels)]
        target = rng.choice([k for k in labels if counts[k] == min(counts[j] for j in labels)])
        counts[target] += 1
        others = [k for k in labels if k != row['answer']]
        rng.shuffle(others)
        others.insert(labels.index(target),row['answer'])
        orders[uid] = ''.join(others)
    return orders


def gold_histograms(questions, orders):
    global_counts = Counter()
    by_size = {}
    for uid, order in orders.items():
        labels = sorted(questions[uid]['options'])
        displayed = labels[order.index(questions[uid]['answer'])]
        counts = by_size.setdefault(len(labels), dict.fromkeys(labels, 0))
        counts[displayed] += 1
        global_counts[displayed] += 1
    return dict(global_counts=dict(sorted(global_counts.items())), by_option_count=by_size,
                max_min_ratio={k:max(h.values())/min(h.values()) if min(h.values()) else None
                               for k,h in by_size.items()})


@dataclass(frozen=True)
class Request:
    split: str
    uid: str
    order: str
    clips: tuple
    adapter: str


def reward(dist, baseline, answer, hit, bonus, deadzone=0.):
    correct = max(dist,key=dist.get) == answer
    delta = dist[answer]-baseline[answer]
    effective = 0. if abs(delta) < deadzone else delta
    return correct + .5*max(-1,min(1,effective)) + bonus*hit, correct, delta
