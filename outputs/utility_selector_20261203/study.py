"""Shared paths, immutable protocol and outcome access checks."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent/'density_screen_20261203'
sys.path.append(str(SCREEN))
from shared import ART as SCREEN_ART, CPU, SPLIT, POOL, CFG, atomic, cpu_only, read, save, require, sha, shifts, object_hash
from split import locked_json, indexed

ROOT = SCREEN_ART.parent
ART = ROOT/HERE.name
E1 = ROOT/'clip_selector_20261128/runs/E1-C-f1-const-9a8b2e35f7d569dd/best.pt'
DENSITIES = ('control','frames','mixed','pixels')
ARMS = ('AB','AX','BX','AY','BY','XY')
MODES = ('main','masked','additive','rank','shuffled')
RULES = dict(seed=42, density=list(DENSITIES), pilot=256, audit=[32,16,16], expansion=744,
    X='equal-weight max over all saved frames x SigLIP stem/bare/joint queries and max Qwen caption x same queries; retrieval order breaks ties',
    Y='round-robin bins in seeded selection order, cycle to next nonempty bin, uniform seeded draw excluding ABX',
    confirmation='one fifth of expansion-only videos by seeded hash, rounded up, whole videos',
    teacher='arithmetic mean aligned log probabilities renormalized; first sorted option breaks ties',
    listwise_target='raw_softmax_T1',
    band_0p11_applies_to='pairwise_eligibility_only',
    pairwise_eligibility='all correctness-discordant comparisons at any gap, no same-correctness comparisons',
    loss='per-question CE with raw softmax(gold log p / 1 nat) over distinct scored pairs, plus unit-weight mean logistic loss favoring correct',
    audit_gate=dict(gap=.11,threshold=.90,min_videos=20,unit='all contrasts eligible on pilot shifts; tie on unused shifts is disagreement'),
    rank_gate=dict(folds=5,gap=.11,threshold=.60,advantage=.05,net_exclusive=0,unit='single-swap, question balanced, score ties half; menu ties favor AB then declared menu order'),
    val_gate=dict(net=5,lower_exclusive=0,better_than='E1 arm C',questions=230,videos=59),
    bootstrap=dict(seed=42,draws=5000,unit='paired whole videos, question weighted, percentile 95%'),
    fit=dict(seed=42,epochs=5,lr=.0004,width=32,optimizer='AdamW',weight_decay=.01),
    singletons='all saved frames up to 30, deployed pixel cap, same R8 ceiling and native grid rules',
    e1_sha256='1d6dced5a9725427c09e1b990f4c32e569ca6c374c1b3c502be5a4bfb9cd3df7')

def density_arg(parser=None):
    parser = parser or argparse.ArgumentParser()
    parser.add_argument('--density',choices=DENSITIES,default='frames')
    return parser

def rules():
    ART.mkdir(exist_ok=True)
    path = ART/'rules.json'
    locked_json(path,RULES)
    stamp = sha(path)+'  rules.json\n'
    target = ART/'rules.json.sha256'
    if not target.exists():
        atomic(target,stamp)
    require(target.read_text()==stamp,'Rules digest mismatch')
    return sha(path)

def run_dir(density,stage):
    require(density in DENSITIES and stage in ('pilot','audit','expand','val4'),'Unknown run')
    return ART/density/stage

def feature_paths(split):
    frame = ROOT/'frame_selector_20261127'
    text = ROOT/'peroption_20261130'
    return dict(pool=ROOT/f'clip_selector_20261128/features-{split}.pt',
                manifest=frame/'manifests'/f'{split}.json', images=frame/'siglip/features'/f'{split}.sqlite',
                refs=text/'texts.sqlite', siglip=text/'siglip.sqlite', qwen=text/'qwen.sqlite')

def feature_files():
    return sorted({p for split in ('train','val') for p in feature_paths(split).values()})

def lock_feature_sources():
    paths = feature_files()
    locked_json(ART/'feature-sources.json',{str(p):sha(p) for p in paths})

def feature_pins():
    manifest = ART/'feature-sources.json'
    pins = read(manifest)
    require(set(pins)=={str(p) for p in feature_files()},'Incomplete feature source manifest')
    return {**pins,str(manifest):sha(manifest)}

def verify_files(receipt):
    for p,h in feature_pins().items():
        require(receipt['files'].get(p)==h,f'Missing or mismatched feature pin {p}')
    for p,h in receipt['files'].items():
        require(sha(Path(p))==h,f'Frozen file changed {p}')
    return object_hash(receipt)

def selector_freeze(density,phase):
    path = ART/density/(phase+'-freeze.json')
    if not path.is_file():
        raise PermissionError(f'{phase} selector freeze required for {density}')
    packet = read(path)
    require(packet['rules']==rules() and packet['phase']==phase and packet['density']==density,'Wrong selector freeze')
    expected = [ART/density/phase/(m+'.pt') for m in MODES]
    require(all(str(p) in packet['files'] for p in [*expected,E1,HERE/'utility.py',HERE/'features_u.py',SCREEN_ART/'split.json']), 'Incomplete selector freeze')
    verify_files(packet)
    return packet
