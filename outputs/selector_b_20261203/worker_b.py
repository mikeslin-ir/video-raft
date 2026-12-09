import sys
from paths_b import *

def worker(stage,card):
    if stage=='regions':
        from regions import extract
        extract(card)
    elif stage=='s2':
        from train_b import run
        run(card)
    else:
        require(stage in ('open','g8','signal','audit'),'Unknown reader stage')
        import score_worker
        run=ART/stage
        packet=read(run/'freeze.json')
        require(packet['registration']==sha(ART/'freeze.json'),'Reader registration mismatch')
        for p,h in packet['files'].items():
            require(sha(Path(p))==h,'Reader input changed')
        score_worker.main(run,stage,card,packet['density'])

if __name__=='__main__':
    from access_b import install
    install()
    worker(sys.argv[1],int(sys.argv[2]))
