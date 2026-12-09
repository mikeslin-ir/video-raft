"""Isolated pilot loop. A completed question is the unit of publication and timing."""
import time

import numpy as np
import torch

from binding import atomic_path, read, save
from fixed_solver import PairedSolver, Solver
from frame_data import pool, schedule
from policy import KLGuard, advantages
from training import checkpoint, groups_for, measure_noise, rollout_step

KINDS = ('gold', 'top8_with_clue', 'top8_without_clue')
# Leave time for an expensive top-8 step, checkpoint, engine teardown and lease release.
STEP_RESERVE = 120


class PilotSolver(Solver):
    requests = 0

    def letters(self, rows):
        scores = super().letters(rows)
        self.requests += len(rows)
        return scores

    def counted_rewards(self, rows):
        before = self.requests
        values = self.rewards(rows)
        return [(v, self.requests - before if i == 0 else 0) for i, v in enumerate(values)]


class Pair(PairedSolver):
    requests = 0

    def rewards(self, rows):
        batch = self.batch('counted_rewards', rows)
        self.requests += sum(count for _, count in batch)
        return [v for v, _ in batch]

    def letters(self, rows):
        # Noise repeats use the other independently initialized engine, bypassing both caches.
        self.connection.send(('letters', rows))
        return self.connection.recv()


def serve(solver, connection):
    connection.send(solver.sha)
    while True:
        try:
            method, rows = connection.recv()
        except EOFError:
            return
        if method not in ('letters', 'counted_rewards'):
            raise ValueError(method)
        connection.send(getattr(solver, method)(rows))


def balanced(uids, seed, count):
    if count % 2 or count < 2 or count > len(uids):
        raise ValueError('Expected an even number of distinct training questions')
    arms = {'gold': [], 'top8': []}
    for uid, kind in schedule(uids, seed):
        if len(arms[kind]) < count // 2:
            arms[kind].append((uid, kind))
    # Interleave the independently shuffled arms so truncated pilots stay balanced.
    return [pair for two in zip(*arms.values(), strict=True) for pair in two]


def midranks(values):
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1)/2)[indices]


def diagnostics(rec, p, cfg, dz):
    hits = torch.tensor(p.labels, dtype=torch.float32)[torch.tensor(rec['draw_indices'])]
    rewards = torch.tensor(rec['rewards'])
    groups = groups_for(p, cfg)
    # Use the production normalization, floor and strict dead-zone comparison.
    aset, _ = advantages(rewards, hits, dict(cfg, lambda_set=1, lambda_frame=0), dz, groups)
    frame, _ = advantages(rewards, hits, dict(cfg, lambda_set=0, lambda_frame=1), dz, groups)
    shares = hits.mean(1).tolist()
    raw = rec['rewards']
    rho = None
    if len(set(shares)) > 1 and len(set(raw)) > 1:
        rho = float(np.corrcoef(midranks(shares), midranks(raw))[0, 1])
    return dict(pool_kind='gold' if p.kind == 'gold' else KINDS[1 if any(p.labels) else 2],
                set_all_zero=bool((aset == 0).all()), frame_abs_mean=float(frame.abs().mean()),
                frame_labels_all_equal=bool(hits.min() == hits.max()),
                frame_adv_all_zero=bool((frame == 0).all()), inclue_per_draw=shares, spearman=rho)


class DeadlineReached(Exception):
    pass


class NoiseBatch:
    def __init__(self, engine, deadline, clock):
        self.engine = engine
        self.sha = engine.sha
        self.deadline = deadline
        self.clock = clock

    def letters(self, rows):
        if self.clock() + STEP_RESERVE >= self.deadline:
            raise DeadlineReached()
        return self.engine.letters(rows)


def train(out, cfg, data, model, solver, deadline, *, count=320, device='cuda:0', clock=time.time,
          timer=time.monotonic, max_steps=None):
    order = balanced(data.uids(), cfg['seed'], count)
    save(out/'schedule.json', order)
    for phase, engine in [('first', solver.local), ('repeat', solver)]:
        if clock() + STEP_RESERVE >= deadline:
            return 'deadline'
        try:
            measure_noise(data, cfg, NoiseBatch(engine, deadline, clock), phase, out)
        except DeadlineReached:
            return 'deadline'
    measured = read(out/'noise.json')['delta_deadzone']
    dz = measured if cfg['delta_deadzone'] == 'auto' else cfg['delta_deadzone']
    data.device = device
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0.)
    guard = KLGuard(cfg)
    longest = 0.
    for step, (uid, kind) in enumerate(order[:max_steps], 1):
        if clock() + max(STEP_RESERVE, 2 * longest + 30) >= deadline:
            return 'deadline'
        start = timer()
        before = solver.requests
        rec = rollout_step(model, opt, data, uid, kind, solver, cfg, guard, step, dz)
        p = pool(data.store, uid, kind)
        rec.update(diagnostics(rec, p, cfg, dz), solver_requests=solver.requests-before)
        # Publish the policy at every boundary. An interrupted next update lives only in memory.
        # Alternating slots keep the last journaled policy intact across either atomic rename.
        rec['checkpoint'] = f'policy-{step % 2}.pt'
        checkpoint(out/rec['checkpoint'], dict(step=step, model=model.state_dict()))
        rec['seconds'] = timer() - start
        longest = max(longest, rec['seconds'])
        save(out/'steps'/f'{step:06d}.json', rec)
        print(f"{step:3d} {rec['pool_kind']:18s} std={rec['stats']['reward_std']:.5f} "
              f"requests={rec['solver_requests']} seconds={rec['seconds']:.2f}", flush=True)
    return 'complete'


def mean(values):
    return float(np.mean(values)) if values else None


def summarize(rows):
    def stats(key):
        return [r['stats'][key] for r in rows]
    def vals(key):
        return [r[key] for r in rows]
    std = stats('reward_std')
    corr = [v for v in vals('spearman') if v is not None]
    seconds = sum(vals('seconds'))
    calls = sum(vals('solver_requests'))
    return dict(groups=len(rows), reward_std_mean=mean(std),
                reward_std_median=float(np.median(std)) if std else None,
                inside_deadzone_share=mean(stats('below_deadzone_share')),
                set_all_zero_share=mean(vals('set_all_zero')), frame_abs_mean=mean(vals('frame_abs_mean')),
                frame_labels_all_equal_share=mean(vals('frame_labels_all_equal')),
                frame_adv_all_zero_share=mean(vals('frame_adv_all_zero')),
                mean_reward=mean(stats('reward_mean')), inclue_share=mean(stats('inclue_share')),
                mean_kl=mean([v for v in stats('kl') if v is not None]), rollbacks=sum(stats('rollback')),
                mean_spearman=mean(corr), spearman_defined=len(corr), seconds_per_step=mean(vals('seconds')),
                solver_requests=calls, solver_requests_per_second=calls/seconds if seconds else None)


def report(out, status, identity, validation_seconds, *, fixture=False):
    rows = [read(p) for p in sorted((out/'steps').glob('*.json'))]
    assert [r['step'] for r in rows] == list(range(1, len(rows)+1))
    cells = {k: summarize([r for r in rows if r['pool_kind'] == k]) for k in KINDS}
    all_groups = summarize(rows)
    noise = read(out/'noise.json') if (out/'noise.json').exists() else None
    # Production's deterministic epoch assigns 1615 gold and 1614 top-8 groups.
    arm_times = {k: mean([r['seconds'] for r in rows if r['pool'] == k]) for k in ('top8', 'gold')}
    train_s = None if None in arm_times.values() else 1615*arm_times['gold'] + 1614*arm_times['top8']
    cfg = identity['config']
    report = dict(status=status, cpu_fixture=fixture, identity=identity, completed_steps=len(rows),
                  measured_deadzone=noise and noise['delta_deadzone'],
                  applied_deadzone=(noise and noise['delta_deadzone']) if cfg['delta_deadzone']=='auto' else cfg['delta_deadzone'],
                  checkpoint=rows[-1]['checkpoint'] if rows else None,
                  noise=noise, pools=cells, overall=all_groups, epoch_questions=3229,
                  projected_train_seconds=train_s, estimated_validation_seconds=validation_seconds,
                  projected_full_epoch_seconds=None if train_s is None else train_s+validation_seconds)
    def fmt(x):
        return 'n/a' if x is None else f'{x:.6g}'
    lines = [f"F1 pilot   {status}   {len(rows)} steps   {'CPU FAKE SOLVER' if fixture else '2 GPUs'}",
             f"Measured dead zone {fmt(report['measured_deadzone'])}   applied {fmt(report['applied_deadzone'])}",
             f"{'metric':32}" + ''.join(f'{k:>20}' for k in (*KINDS, 'overall'))]
    for key in all_groups:
        lines.append(f'{key:32}' + ''.join(f'{fmt(c[key]):>20}' for c in (*cells.values(), all_groups)))
    label = "CPU fixture arithmetic" if fixture else "2 GPUs"
    lines += [f"Projected training seconds (3,229 questions)  {fmt(train_s)}",
              f"Estimated production validation seconds       {fmt(validation_seconds)}",
              f"Projected full epoch seconds ({label})  {fmt(report['projected_full_epoch_seconds'])}",
              "Per-question Spearman uses average ranks and omits constant inputs.",
              "Frame advantages are unweighted and normalized within each draw's clip budget.",
              "All-equal labels compares all sampled labels in a question. Group means have equal weight.",
              "Requests count uncached letter prefills on both engines per elapsed training second.",
              "Epoch projection weights measured arm times and adds the study's validation estimate."]
    with atomic_path(out/'pilot_report.txt') as path:
        path.write_text('\n'.join(lines)+'\n')
    save(out/'pilot_report.json', report)
    return report
