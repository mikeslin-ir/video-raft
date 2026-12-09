"""CPU preference training, with a video-disjoint inner stopping split inside every outer fold."""
import copy
import itertools
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from logged import train_logs
from paths import ANCHOR, ART, CODE, E2, FEATURES, read, sha, write
from vendored_policy import Data, Policy

CFG=read(CODE/'config.json')
STARTS={'retriever-copy':E2/'starts/retriever-copy.pt','E0':FEATURES/'runs/warm-s42/best.pt'}

def cpu_only():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.getpriority(os.PRIO_PROCESS,0)>=10
    assert len(os.sched_getaffinity(0))<=16
    torch.set_num_threads(min(len(os.sched_getaffinity(0)),8))
    torch.set_num_interop_threads(1)
    torch.manual_seed(CFG['seed'])

def load_policy(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=Policy(2560,state['width']).eval()
    net.load_state_dict(state['state'])
    return net

def inputs(data,ix,rank_only):
    q,clips,meta,valid=data.inputs(ix)
    if rank_only:
        q.zero_()
        clips.zero_()
        meta[:,:,:3]=0
    return q,clips,meta,valid

class Menus:
    def __init__(self,records,ix,vid):
        self.uids=sorted(records)
        self.videos=np.array([vid[u] for u in self.uids])
        self.ix=torch.tensor([ix[u] for u in self.uids])
        n=len(records)
        m=max(map(len,records.values()))
        self.sets=torch.zeros(n,m,32)
        self.valid=torch.zeros(n,m,dtype=torch.bool)
        self.anchor=torch.zeros(n,dtype=torch.bool)
        self.labels=torch.zeros(n,m,2,dtype=torch.float64)
        self.shuffle=self.labels.clone()
        rng=np.random.default_rng(CFG['shuffle_seed'])
        for i,u in enumerate(self.uids):
            menu=records[u]
            self.anchor[i]=ANCHOR in menu
            for j,ranks in enumerate(sorted(menu)):
                self.sets[i,j,list(ranks)]=1
                self.valid[i,j]=True
                self.labels[i,j]=torch.tensor(np.mean(menu[ranks],axis=0))
            self.shuffle[i,:len(menu)]=self.labels[i,rng.permutation(len(menu))]
        self.random=(self.labels[:,:,0]*self.valid).sum(1)/self.valid.sum(1)

    def weights(self,conf,shuffled):
        c,l=(self.shuffle if shuffled else self.labels).unbind(-1)
        dc=c[:,:,None]-c[:,None,:]
        dl=l[:,:,None]-l[:,None,:]
        w=(dc>0).float()+conf*((dc==0)&(dl>CFG['confidence_margin_nats'])).float()
        w*=self.valid[:,:,None]&self.valid[:,None,:]
        return w/w.sum((1,2),keepdim=True).clamp_min(1e-12)

def set_scores(logits,sets):
    # Zero invalid clip positions before reducing. All menu sets consist of valid ranks.
    return torch.bmm(sets,logits.masked_fill(~logits.isfinite(),0).unsqueeze(-1)).squeeze(-1)

def pair_loss(scores,weights):
    return (F.softplus(scores[:,None,:]-scores[:,:,None])*weights).sum((1,2)).mean()

def test_gradient():
    x=torch.zeros(1,32,requires_grad=True)
    masks=torch.zeros(1,2,32)
    masks[0,0,:8]=1
    masks[0,1,1:9]=1
    w=torch.zeros(1,2,2)
    w[0,0,1]=1
    s=set_scores(x,masks)
    loss=pair_loss(s,w)
    loss.backward()
    assert x.grad[0,0]<0 and x.grad[0,8]>0
    assert torch.count_nonzero(x.grad)==2
    s2=set_scores(x.detach()-.1*x.grad,masks)
    assert s2[0,0]>s2[0,1] and pair_loss(s2,w)<loss
    return dict(preferred_only_grad=x.grad[0,0].item(),other_only_grad=x.grad[0,8].item(),
                shared_grad=x.grad[0,1].item(),margin_after_step=(s2[0,0]-s2[0,1]).item())

def grouped(videos,k,seed):
    unique,counts=np.unique(videos,return_counts=True)
    order=np.random.default_rng(seed).permutation(len(unique))
    order=sorted(order,key=lambda j:-counts[j])
    groups=[[] for _ in range(k)]
    loads=[0]*k
    for j in order:
        i=loads.index(min(loads))
        groups[i].append(unique[j])
        loads[i]+=int(counts[j])
    return [torch.from_numpy(np.flatnonzero(np.isin(videos,g))) for g in groups]

def partitions(m):
    folds=grouped(m.videos,CFG['outer_folds'],CFG['seed'])
    parts=[]
    receipt=[]
    for i,test in enumerate(folds):
        other=torch.cat([f for j,f in enumerate(folds) if i!=j]).sort().values
        inner=grouped(m.videos[other],round(1/CFG['inner_stop_fraction']),CFG['seed']+i+1)
        stop=other[inner[0]]
        train=other[torch.cat(inner[1:])].sort().values
        assert len(set(m.videos[train]) & set(m.videos[stop]))==0
        assert len(set(m.videos[other]) & set(m.videos[test]))==0
        parts.append((train,stop,test))
        receipt.append({name:[m.uids[j] for j in q] for name,q in [('train',train),('stop',stop),('outer',test)]})
    assert torch.equal(torch.cat(folds).sort().values,torch.arange(len(m.uids)))
    write('folds.json',receipt)
    return parts

@torch.no_grad()
def predict(net,data,m,indices,rank):
    return torch.cat([net(*inputs(data,m.ix[ix],rank)) for ix in indices.split(32)])

@torch.no_grad()
def evaluate(net,data,m,ix,rank):
    logit=predict(net,data,m,ix,rank)
    scores=set_scores(logit.double(),m.sets[ix].double()).masked_fill(~m.valid[ix],-torch.inf)
    best=scores.argmax(1) # lexical order puts the retriever first where present
    return best

def fit(data,m,recipe,mode,ix,stop,epochs,reference,weights,fold):
    init,conf,kl=recipe
    rank=mode=='rank'
    net=load_policy(STARTS[init])
    opt=torch.optim.Adam(net.parameters(),lr=CFG['lr'])
    generator=torch.Generator().manual_seed(CFG['seed']+fold)
    ix=ix[weights[ix].sum((1,2))>0]
    best_value=-1
    history=[]
    stopping_labels=m.shuffle if mode=='shuffled' else m.labels
    for epoch in range(1,epochs+1):
        for b in ix[torch.randperm(len(ix),generator=generator)].split(CFG['batch_size']):
            logits=net(*inputs(data,m.ix[b],rank))
            scores=set_scores(logits,m.sets[b])
            lp=logits.log_softmax(-1)
            dkl=(lp.exp()*(lp.masked_fill(~lp.isfinite(),0)-reference[b])).sum(1).mean()
            loss=pair_loss(scores,weights[b])+kl*dkl
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if stop is not None:
            pred=evaluate(net,data,m,stop,rank)
            value=stopping_labels[stop,pred,0].sum().item()
            history.append(value)
            if value>best_value:
                best_epoch,best_value,best_state=epoch,value,copy.deepcopy(net.state_dict())
            if epoch-best_epoch>=CFG['patience']:
                break
    if stop is not None:
        net.load_state_dict(best_state)
        return net,best_epoch,history
    return net,epochs,history

def fold_metrics(m,ix,pred):
    correct=m.labels[ix,pred,0]
    subset=m.anchor[ix]
    sc=m.shuffle[ix,pred,0]
    return dict(n=len(ix),correct=float(correct.sum()),random=float(m.random[ix].sum()),
                anchor_n=int(subset.sum()),anchor=float(m.labels[ix[subset],0,0].sum()),
                paired=float(correct[subset].sum()),null_labels=float(sc.sum()))

def run():
    cpu_only()
    start=time.monotonic()
    print('gradient unit test PASS',test_gradient())
    data=Data('train')
    records,videos,ix,counts=train_logs(data)
    m=Menus(records,ix,videos)
    parts=partitions(m)
    write('data-counts.json',counts)
    allq=torch.arange(len(m.uids))
    references={}
    def ref(init,rank):
        if (init,rank) not in references:
            lp=predict(load_policy(STARTS[init]),data,m,allq,rank).log_softmax(-1)
            references[init,rank]=lp.masked_fill(~lp.isfinite(),0)
        return references[init,rank]
    def cv(recipe,mode):
        init,conf,kl=recipe
        weights=m.weights(conf,mode=='shuffled')
        result=dict(recipe=recipe,mode=mode,folds=[])
        for f,(train,stop,test) in enumerate(parts):
            net,ep,hist=fit(data,m,recipe,mode,train,stop,CFG['max_epochs'],ref(init,mode=='rank'),weights,f)
            pred=evaluate(net,data,m,test,mode=='rank')
            result['folds'].append(dict(fold=f+1,epoch=ep,inner_history=hist,**fold_metrics(m,test,pred)))
        result['correct']=sum(f['correct'] for f in result['folds'])
        print('CV',mode,recipe,'folds',[f['correct'] for f in result['folds']],
              'pooled',result['correct'],'/',len(m.uids),'elapsed',round(time.monotonic()-start),'s',flush=True)
        return result
    results=[]
    for recipe in itertools.product(CFG['inits'],CFG['confidence_weights'],CFG['kl_weights']):
        results.append(cv(recipe,'full'))
        write('cv.json',results)
    winner=max(results,key=lambda r:r['correct'])
    recipe=winner['recipe']
    controls=[cv(recipe,mode) for mode in ('rank','shuffled')]
    results.extend(controls)
    write('cv.json',results)
    frozen={}
    for result in [winner,*controls]:
        mode=result['mode']
        epochs=int(np.median([row['epoch'] for row in result['folds']]))
        net,_,_=fit(data,m,recipe,mode,allq,None,epochs,ref(recipe[0],mode=='rank'),m.weights(recipe[1],mode=='shuffled'),100)
        name=f'{mode}.pt'
        torch.save(dict(state=net.state_dict(),width=net.score.in_features,K=32,recipe=list(recipe),
                        input_mode=mode,epochs=epochs),ART/name)
        frozen[mode]=dict(file=name,sha256=sha(ART/name),epochs=epochs)
    probs=m.labels[:,:,0]
    var=((probs-m.random[:,None]).square()*m.valid).sum(1)/m.valid.sum(1)
    write('freeze.json',dict(recipe=recipe,models=frozen,config_sha256=sha(CODE/'config.json'),
                             init_sha256={k:sha(v) for k,v in STARTS.items()},gradient_test=test_gradient(),
                             chance_sd=var.sum().sqrt().item(),seconds=time.monotonic()-start))
    print('Frozen',frozen)

if __name__=='__main__':
    run()
