from pathlib import Path
from importlib.metadata import version
from p1_common import ART,A4,CODE,DATA,ROOT,STUDY,SIZE,M2T,ARMS
from context_z import check,sha,verified,signed

DOC=CODE/'P1-prereg.md'
REG=CODE/'registration.P1.json'
STAMP=CODE/'P1-prereg.sha256'

def checksum():
    return ''.join(f'{sha(p)}  {p.name}\n' for p in (DOC,REG))

def register():
    from p1_inventory import census
    archive,batches,report=census()
    for name,packet in [('archive',archive),('batches',batches),('census',report)]:
        signed(ROOT/(name+'.json'),packet)
    files=[*CODE.glob('*.py'),DOC,*(ROOT/(n+'.json') for n in
           ('model','fit-diagnostics','pair-reproduction','archive','batches','census')),
           *(ROOT/'prepared'/s/(n+'.json') for s in SIZE for n in ('plan','pairs','requests','source-jpegs')),
           STUDY/'registration.json',ART/'m2train/finished.json',ART/'m2prep/oof.json',ART/'s1.json',
           DATA/'selector_v4_20261204/freeze.json',DATA/'s7_final_20261204/freeze.json',
           *(ART/s/'decision.json' for s in ('open','held')),A4/'commit.json',
           *(STUDY/n for n in ('runtime_z.py','layouts.py','m2_data.py','method.py','m2_adapter.py',
              'worker.py','launch.py','holder_z.py','a5/a5_plan.py','a5/a5_reads.py','a5/worker.py',
              'a5/run_a5.py','a6/a6_inputs.py','v1/v1_reads.py','evaluation_z.py','context_z.py')),
           *(STUDY.parent/n for n in ('grpo_v5_20261204/reader_v5.py','density_screen_20261203/density.py',
             'density_screen_20261203/prepare.py','s7_final_20261204/hardware.py','s7_final_20261204/s7.py'))]
    # Prior decisions bind table bytes. Reading the outcome tables is reserved for scoring.
    signed(REG,dict(study='P1 exploratory dev',adapter=M2T,questions=SIZE,arms=list(ARMS),
           reader=dict(rotations='floor(j*n_options/4), j=0..3',thumbnails=8,dense=2,context_limit=32768),
           fit=dict(questions=2940,videos=747,video_folds=5,ridge=0.1,weight='equal eligible question'),
           gates=dict(p1b_lv_min_net=8,p1b_lv_lower_bound_exclusive=0,pooled_cg_net_exclusive=0,
                      contrast_requires_primary=True,contrast_lv_lower_bound_exclusive=0,
                      p1a_timed_lv_net_exclusive=0,p1a_pooled_cg_net_inclusive=0),
           idea_d='CPU replay only',pins={str(p):sha(p) for p in files},
           versions={p:version(p) for p in ('numpy','torch','transformers','peft','pillow')},
           bootstrap=dict(draws=5000,seed=42,unit='whole video'),v1_overlap=dict(cg_fit=4,lvbench=5,questions=27)))
    if STAMP.exists():
        check(STAMP.read_text()==checksum(),'Existing registration differs')
    else:
        with STAMP.open('x') as f:
            f.write(checksum())

def registration():
    check(STAMP.read_text()==checksum(),'Preregistration checksum drift')
    reg=verified(REG)
    check(reg['adapter']==M2T and reg['questions']==SIZE and all(version(p)==v for p,v in reg['versions'].items()),
          'Runtime registration drift')
    for path,digest in reg['pins'].items():
        check(sha(Path(path))==digest,'Registered input drift '+path)
    return sha(REG),reg
