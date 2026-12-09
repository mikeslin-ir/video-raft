"""Static registration plus append-only per-phase source and archive receipt pins."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from context_z import ART, HERE, OUT, check, key, read, sha, signed, verified
import s7

def pin_frames(root,plan):
    paths = set()
    for q in plan['questions'].values():
        for v in q['views'].values():
            for c,ii in zip(v['clips'],v['indices'],strict=True):
                paths.update(plan['clips'][c]['frame_files'][i] for i in ii)
    paths = sorted(map(Path,paths))
    with ThreadPoolExecutor(8) as pool:
        hashes = dict(zip(map(str,paths),pool.map(sha,paths),strict=True))
    signed(root/'source-jpegs.json',hashes)

def make(destination=HERE/'registration.json'):
    # Extend the signed, pre-outcome inventory without visiting historical
    # results or rebuilding any of its protected population projections.
    from m2_data import BASE,PREP
    previous = HERE/'registration.A1-prereg.json'
    check(sha(previous)=='ac2b3a199ad3c4fa8e56d3ca316b3c537ecc5190539b1e7bc55a2cba93a588c8',
          'Pre-outcome registration changed')
    packet = verified(previous)
    stages = packet['groups']
    check(sha(HERE/'registration.v1.json')==packet['previous_registration_sha256'] and
          sha(HERE/'decision-rule.json')==stages['code'][str(HERE/'decision-rule.json')],'Decision rule drift')
    before_fix = HERE/'registration.A1-before-fix1.json'
    check(sha(before_fix)=='e856578520b650a86872ae8aa232ca18645b9ab1537113fc58e20ba66e5bf938','Pre-fix ledger drift')
    packet['A1_fix1'] = {
        'previous_ledger_sha256': sha(before_fix),
        'registration': 'Pre-outcome implementation fix, before any study GPU run or study outcome read. '
                        'The A1 decision rule is unchanged except for label-join timing. CPU opendecide '
                        'joins open answers once, after zoom and trained predictions are both committed. '
                        'Production training requires a current learning, restoration and parity smoke.'
    }
    parent = OUT/'solver_retrain_20261122'
    code = [*sorted(HERE.glob('*.py')),previous,before_fix,HERE/'README.md',HERE/'codex_m2design.log',HERE/'codex_m2review.log',
            BASE/'logs/fit-nb-s42.log',BASE/'study.py',BASE/'configs/nb-s42.json',
            parent/'train_evidence.py',parent/'options.py',parent/'checkpoints/B1/training_config.json',
            *sorted((OUT.parent/'VTS/code/utils').glob('*.py'))]
    stages['code'].update({str(p):sha(p) for p in code})
    files = [PREP/n for n in ('manifest.json','full-reference.json','coverage.json','grids.json','source-jpegs.json','oof.json','lengths.json')]
    files += [s7.CG/'inputs'/n for n in ('train-top32.jsonl','test-top32.jsonl','val-top32.jsonl')]
    files += [s7.BASE/'density_screen_20261203/split.json']
    stages['m2prep'] = {str(p):sha(p) for p in files}
    packet['preregistration_sha256'] = sha(previous)
    signed(destination,packet)

PARITY_FILES = ('README.md','a1_tests.py','gates.py','ledger.py','parity_diag.py','parity_tests.py','smoke_probe.py',
                'codex_parity_check.log','parity_diag.out')
PLOTFIX_FILES = ('README.md','ledger.py','m2_curves.py','m2_train.py','plotfix_tests.py')
A3_FILES = ('README.md', 'a3_tests.py', 'budget.py', 'evaluation_z.py', 'gates.py', 'ledger.py',
            'secondary_test.py', 'worker.py', 'a2_runtime/access.py', 'a2_runtime/predictor.py')

def a3_registration():
    packet = verified(HERE/'registration.A3.json')
    a2 = HERE/'registration.A2.json'
    prereg = sha(HERE/'A3-prereg.md')
    check(packet['amendment'] == 'A3' and packet['arm'] == 'M2T-Z'
          and packet['base_registration_sha256'] == sha(HERE/'registration.json')
          and packet['previous_registration_sha256'] == sha(a2)
          and verified(a2)['previous_registration_sha256'] == sha(HERE/'registration.plotfix.json')
          and packet['decision_rule_sha256'] == sha(HERE/'decision-rule.json')
          and packet['preregistration_sha256'] == prereg
          and (HERE/'A3-prereg.sha256').read_text().split() == [prereg, 'A3-prereg.md']
          and set(packet['files']) == set(A3_FILES), 'A3 registration binding mismatch')
    return packet

def verify(stage,data):
    base = HERE/'registration.json'
    groups = verified(base)['groups']
    # DDP checkpoints and reports bind the exact base bytes across restart.
    # Apply launch-time code amendments in order without changing that identity.
    parity_path = HERE/'registration.parity.json'
    parity = verified(parity_path)
    check(parity['base_registration_sha256']==sha(base) and set(parity['files'])==set(PARITY_FILES),
          'Parity registration binding mismatch')
    groups['code'].update({str(HERE/name):digest for name,digest in parity['files'].items()})
    plotfix = verified(HERE/'registration.plotfix.json')
    check(plotfix['previous_registration_sha256']==sha(parity_path) and set(plotfix['files'])==set(PLOTFIX_FILES),
          'Plotting registration binding mismatch')
    groups['code'].update({str(HERE/name):digest for name,digest in plotfix['files'].items()})
    a3 = a3_registration()
    for amendment in (verified(HERE/'registration.A2.json'), a3):
        groups['code'].update({str(HERE/name):digest for name,digest in amendment['files'].items()})
    if stage in ('test', 'lvbench'):
        for prior in ('open', 'held'):
            check(sha(ART/prior/'decision.json') == a3[prior+'_decision_sha256'], 'A3 '+prior+' decision drift')
    use = ['code']
    if data and stage=='opendecide':
        path = s7.S1/'open-features.npz'
        check(sha(path)==groups['open'][str(path)],'Open clue source drift')
    elif data:
        if stage!='smoke':
            use+=['common']
        if stage in ('m2train','m2smoke'):
            use+=['m2prep']
            from m2_data import PREP
            pins = verified(PREP/'source-jpegs.json')
            with ThreadPoolExecutor(8) as pool:
                check(all(actual==h for actual,h in zip(pool.map(sha,map(Path,pins)),pins.values())),
                      'Training JPEG drift')
        if stage in ('fit','held','m2train','m2smoke'):
            use+=['train']
        if stage=='smoke':
            use+=['smoke','lvbench']
        if stage=='m2open':
            use+=['open']
        if stage in ('open','lvbench','test'):
            use+=[stage]
        if stage not in ('fitrule',):
            use+=['solver']
    for group in use:
        for name,h in groups[group].items():
            check(sha(Path(name))==h,'Registration drift '+name)

if __name__=='__main__':
    make(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'registration.json')
