"""Child registration with verification against the original parent source hashes."""
import argparse
import hashlib
import json
from paths_b import ART, CODE, atomic, locked_json, read, require, sha, verify_registration

PARENT = 'd80a0aa8cb7d427bae8afd5ca2f3ecb3027ed1e1ec7354c3620f19a001039c0e'
PREVIOUS = '532e7e491ed33f557b34b1f11ab62b93312b5399210e4b15a296636d72aaa271'
S3_DIGEST = '4084f3ba596d311ee9ff172a3d65ea8222444de1afe845dbe3f5786f26038e1f'
LEDGER = ART / 'online-freeze.json'
STAMP = LEDGER.with_suffix('.json.sha256')
FILES = ('launch.py', 'paths_b.py', 'signal_b.py', 'online/freeze.py', 'online/pipeline.py',
         'online/policy.py', 'online/fit.py', 'online/reader.py', 'online/evaluate.py',
         'online/worker.py', 'online/hardware.py', 'online/cpu_test.py')
DECISIONS = dict(
    sampling='Calibrate on the entire valid pool of each question in the incoming block, equal question weight. '
             'Continue a dedicated CPU Gumbel generator seeded 42, in allocation order. Save canonical old and clue logits, '
             'checkpoint digest, T and post-draw RNG before reader calls. For the 768 gate evaluate exact diversity of '
             'the updated policy on the same 128 questions (block 6), at its unchanged sampling T.',
    optimizer='Use global batches of 8 in seeded SHA shuffle order, deterministic two-rank gradient sums. '
              'Average clue loss over eligible questions in the batch. Use block T for clue probabilities and raw logits for additive utility. '
              'Check mean full-block old-to-current KL after every step; retain the crossing step. Control uses '
              'the same order, coefficients and optimizer, without KL regularization or KL stopping.',
    preferences='Online uses current probe comparisons plus all distinct scored sets of the immediately preceding '
                'block as older replay, paired by shuffled position (one pass over the preceding block split across '
                'current batches). Control uses all distinct current scored sets plus that same older replay. '
                'Within a question average eligible contrasts, giving an eligible matched controlled comparison '
                'half the weight when ordinary contrasts also exist. Equal weight per eligible preference question. '
                'Only S4/S5 acquisitions supply these labels. Reused S3 shifts count only for identical acquired actions.',
    swaps='Apply frozen anchor and retained rank. Search registered clue candidates in swap-hash order, or alternatives '
          'in descending policy order with retrieval ties. Prefer the first fully matched candidate within the assigned '
          'challenger class. If no match exists use the first candidate as ordinary. Empty clue class falls back to policy.',
    budget='Use exact identical mixed receipts from S3 for training. Open uses S1/density and prior B open receipts. '
           'Budget training separately from the 1044-rotation open arms. Dry estimates use S3 observed duplicate rate and '
           '2.1 s/forward; listings before policy-dependent acquisitions are forecasts.',
    control='On an S4 miss fit the same-data control on the six completed S4 blocks only. Keep S1 as incumbent. '
            'At S6 reuse the 768 result as the truncated GRPO endpoint and score the S4-only control descriptively. '
            'Skip the k4 challenge on this stopped selection path.',
    gates='Use the full precision s in the pinned S3 result for training and diagnostics, and the full precision '
          'archived clue mean and R2-mixed mean. S6 uses registered tie order. '
          'Use frozen S1 scores or selector logits for top four, retrieval display, native R8 ceiling, six frames '
          'without spill at cap 262144 for k4 and R4. A tie with R4 fails. Only registered complete full-open arms count.',
    execution='Singleton controller lock; two physical cards for reader and selector passes. Immutable acquisition before '
              'update, atomic checkpoint followed by completion receipt. Report phase wall times and reader forward seconds.',
    block_diagnostics='Logging-only amendment to 13fe53f237029704556bdeab12bb51f2d8ba03d968421493ed098a4227fb6c8d. '
                      'For each S4/S5 block report sampling-snapshot expected diversity and realized distinct-pair counts '
                      'over all four fresh draws per question. Pool all draws for linear absolute advantage quantiles, '
                      'maximum, the inclusive 0.11 raw leave-one-out gap fraction, mean reward, and the fraction strictly '
                      'above their four-draw question mean. Average greedy reward once per question with a scored snapshot '
                      'greedy pair in any arm (null if none). Report retained-step mean KL, steps including any crossing '
                      'step, and measured selector update wall seconds. Objective, draws, reader calls and gates are unchanged.',
    pre_s4_amendment=f'Amends {PREVIOUS} before online scoring. Use the S3 draw-only scale 0.25304317389613007. '
                     'Calibration ranks temperatures by absolute distance from overlap 1 among candidates with '
                     'diversity >= 3. Calibration and S4 admission accept overlap in [0.85, 1.15], inclusive. '
                     'Replaying the frozen S3 logits retains T=0.7071067811865476. Block receipts must agree with '
                     'the verified state on identity, metrics and T. Online launches may reclaim release flags only '
                     'for a recorded dead PID on this host. Refuse live, remote, or unverifiable owners.'
)
BASE_INPUTS = ('s2-parallel-freeze.json', 's2/fit.json', 's2/picks-freeze.json',
               'open/decision.json', 'open/metrics.json','open/freeze.json',
               'signal/results.json','signal/freeze.json','signal/policy.json','signal/menu.json',
               'regions/complete.json','s2/timing.json','signal/schedule.json')

def pinned_s3_result():
    data = (ART/'signal/results.json').read_bytes()
    require(hashlib.sha256(data).hexdigest()==S3_DIGEST,'S3 result checksum')
    return json.loads(data)

def original_digest(path):
    data = path.read_bytes()
    if path.name in ('launch.py','paths_b.py'):
        lines = data.splitlines(keepends=True)
        begin = [i for i,l in enumerate(lines) if l.strip() == b'# BEGIN S4-S6 registered extension']
        end = [i for i,l in enumerate(lines) if l.strip() == b'# END S4-S6 registered extension']
        require(len(begin) == len(end) == 1 and begin[0] < end[0], 'Extension boundaries')
        data = b''.join(lines[:begin[0]] + lines[end[0]+1:])
    # Reverse only the registered S3 edits before checking the historical digest.
    substitutions = {'signal_b.py':(b'require(.85 <= o <= 1.15,', b'require(gap<=.15,'),
                     'launch.py':(b"Fixed advantage scale {m['s']}", b"Fixed advantage scale {m['s']:.5f}")}
    if path.name in substitutions:
        amended, original = substitutions[path.name]
        require(data.count(amended)==1,'Missing registered S3 edit')
        data = data.replace(amended,original)
    return hashlib.sha256(data).hexdigest()

def receipt():
    digest = sha(LEDGER)
    require(STAMP.read_text() == f'{digest}  {LEDGER.name}\n', 'Online amendment checksum')
    packet = read(LEDGER)
    require(packet['parent'] == PARENT == sha(ART/'freeze.json'), 'Online parent changed')
    return packet

def verify_extension(path, historical_hash):
    packet = receipt()
    require(original_digest(path) == historical_hash and sha(path) == packet['files'][path.name],
            'Parent source or registered extension changed: ' + path.name)

def verify(create=False):
    require(sha(ART/'freeze.json') == PARENT, 'Parent identity')
    packet = dict(parent=PARENT, rules=DECISIONS, files={f:sha(CODE/f) for f in FILES},
                  inputs={f:sha(ART/f) for f in BASE_INPUTS})
    s3 = pinned_s3_result()
    decision = read(ART/'open/decision.json')
    require(decision['selected']=='clue' and decision['registration']==PARENT and
            decision['picks']==sha(ART/'s2/picks-freeze.json') and decision['reader']==sha(ART/'open/freeze.json'),
            'Invalid selected warm start')
    require(s3['decision']=='PASS' and s3['s']==0.25304317389613007 and
            s3['policy']==sha(ART/'signal/policy.json') and
            read(ART/'signal/policy.json')['decision']==sha(ART/'open/decision.json'), 'Invalid S3 lineage')
    require(read(ART/'s2/fit.json')['parallel_registration']==sha(ART/'s2-parallel-freeze.json'),
            'S2 execution registration mismatch')
    if create:
        for f in ('paths_b.py','launch.py','signal_b.py'):
            require(original_digest(CODE/f) == read(ART/'freeze.json')['files'][str(CODE/f)], 'Original bytes changed')
        locked_json(LEDGER, packet)
        if not STAMP.exists():
            atomic(STAMP, f'{sha(LEDGER)}  {LEDGER.name}\n')
    require(receipt() == packet, 'Amended source or input changed')
    require(verify_registration() == PARENT, 'Parent dependencies changed')
    return sha(LEDGER)

if __name__ == '__main__':
    from access_b import install
    from shared import cpu_only
    cpu_only()
    install()
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    print(verify(parser.parse_args().freeze))
