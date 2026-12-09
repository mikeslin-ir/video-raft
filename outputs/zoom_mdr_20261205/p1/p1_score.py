from p1_common import install,runtime_dirs,ART,A4,ROOT,STUDY,SIZE,ARMS,TABLES,Z,S,B,N,A,permit
if __name__=='__main__':
    install('scorer')
from context_z import check,key,read,sha,signed,verified
runtime_dirs()
import numpy as np
from p1_reads import binding,collect
from p1_registration import registration

def committed(identity):
    packet=verified(ROOT/'commit.json')
    rows=verified(ROOT/'blind-questions.json')
    preds,expected=binding(rows,identity)
    check(packet==expected and verified(ROOT/'predictions.json')==preds,'Corrupt prediction commitment')
    check(rows==collect(identity),'Prediction replay differs from receipts')
    return rows,packet

def outcomes():
    identity,_=registration()
    rows,packet=committed(identity)
    gold={}
    for split,path in TABLES.items():
        token=permit.set(path)
        try:
            if split=='lvbench':
                import s7
                parent=verified(A4/'commit.json')
                prior=verified(path)
                digest=verified(STUDY/'registration.json')['groups']['label_stream_only'][str(s7.qpath('lvbench'))]
                check(prior['commit']==key(parent) and prior['label_sha256']==digest and
                      parent['uid_hash']==key(sorted(rows[split])),'Wrong A4 committed outcome table')
                old=prior['rows']
            else:
                check(sha(path)==verified(ART/split/'decision.json')['questions_sha256'],'Wrong CG committed outcome table')
                old=verified(path)
        finally:
            permit.reset(token)
        check(rows[split].keys()==old.keys(),'Outcome population drift')
        gold[split]={}
        for u,row in rows[split].items():
            record=old[u]
            if split!='lvbench':
                check((row['video'],row['options'])==(record['video'],record['options']),'CG identity drift')
            g=record['gold']
            check(type(g) is int and 0<=g<len(row['options']),'Invalid prior gold')
            gold[split][u]=g
    return rows,gold,packet

CONTRASTS=((B,Z),(B,N),(N,Z),(A,Z),(S,Z))
def summarize(rows,gold):
    rng=np.random.default_rng(42)
    splits,cluster,totals,reps={},{},{},{}
    def report(total,draws):
        n=int(total[-1])
        arms={a:dict(correct=int(total[i]),accuracy=float(total[i]/n)) for i,a in enumerate(ARMS)}
        comparisons={}
        for idx,(a,b) in enumerate(CONTRASTS):
            i,j=ARMS.index(a),ARMS.index(b)
            fixes,breaks=map(int,total[len(ARMS)+2*idx:len(ARMS)+2*idx+2])
            delta=100*(draws[:,i]-draws[:,j])/draws[:,-1]
            comparisons[a+' - '+b]=dict(fixes=fixes,breaks=breaks,net=fixes-breaks,discordance=fixes+breaks,
                discordance_rate=(fixes+breaks)/n,delta_pp=100*(fixes-breaks)/n,
                ci95_pp=np.percentile(delta,[2.5,97.5]).tolist())
        return dict(questions=n,arms=arms,paired=comparisons)
    timed_n=timed_net=0
    for split in SIZE:
        by_video={}
        for u in sorted(rows[split]):
            row=rows[split][u]
            flags={a:int(v==gold[split][u]) for a,v in row['predictions'].items()}
            vec=[flags[a] for a in ARMS]
            for a,b in CONTRASTS:
                vec.extend([int(flags[a]>flags[b]),int(flags[a]<flags[b])])
            vec=np.array([*vec,1])
            video=row['video']
            by_video[video]=by_video.get(video,0)+vec
            if split=='lvbench' and row['timed']:
                timed_n+=1
                timed_net+=flags[A]-flags[Z]
        table=np.stack([by_video[v] for v in sorted(by_video)])
        cluster[split]={v:dict(questions=int(t[-1]),fixes=int(t[len(ARMS)]),breaks=int(t[len(ARMS)+1]))
                        for v,t in by_video.items()}
        totals[split]=table.sum(0)
        reps[split]=table[rng.integers(len(table),size=(5000,len(table)))].sum(1)
        splits[split]=dict(videos=len(table),**report(totals[split],reps[split]))
    pooled=report(totals['open']+totals['held'],reps['open']+reps['held'])
    lv,cg=splits['lvbench']['paired'],pooled['paired']
    primary=B+' - '+Z
    eng=A+' - '+Z
    passes=lv[primary]['net']>=8 and lv[primary]['ci95_pp'][0]>0 and cg[primary]['net']>0
    check(timed_net==lv[eng]['net'],'P1a fallback changed net')
    return dict(label='exploratory dev; no untouched test remains',splits=splits,pooled_cg=pooled,
                timed_lv=dict(questions=timed_n,net=timed_net),p1b_zall_discordance_by_video=cluster,
                gates=dict(p1b=passes,contrast_specific=passes and lv[B+' - '+N]['ci95_pp'][0]>0,
                           p1a=timed_net>0 and cg[eng]['net']>=0),
                v1_overlap=dict(cg_fit_videos=4,lvbench_videos=5,v1_questions=27))
def score():
    rows,gold,packet=outcomes()
    return signed(ROOT/'summary.json',dict(registration=packet['registration'],commit=key(packet),
                  bootstrap=dict(draws=5000,seed=42,unit='video'),**summarize(rows,gold)))
if __name__=='__main__':
    score()
