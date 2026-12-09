"""S2 fit, selection on held-out train videos, and deterministic open picks."""
from functools import lru_cache
from statistics import mean
from time import monotonic
import numpy as np
import torch
import torch.nn.functional as F
from paths_b import *
from regions import ROOT, partition, offsets, validate_video
from selector import Selector, distribution, greedy, clue_loss, pref_loss

class Bank:
    def __init__(self,split):
        require(split in ('train','open'),'Only train/open features authorized')
        self.rows=read(ART/(split+'.json'))
        if split=='train':
            d=torch.load(TRAIN,map_location='cpu',mmap=True,weights_only=True)
        else:
            require(sha(S1/'open-features.npz')==OPEN_FEATURES_SHA,'Open feature identity')
            with np.load(S1/'open-features.npz') as a:
                d={k:torch.from_numpy(a[k]) for k in ('clips','meta','valid')}
                d.update(uids=a['uids'].tolist(),ids=[[v for v in ids if v] for ids in a['ids'].tolist()])
        self.index={u:i for i,u in enumerate(d['uids'])}
        require(self.index.keys()==self.rows.keys() and all(
            d['ids'][i]==self.rows[u]['ids'] and int(d['valid'][i].sum())==len(d['ids'][i])
            for u,i in self.index.items()),'Feature row join')
        self.captions,self.meta=d['clips'],d['meta']
        self.catalog=read(ART/'catalog.json')
        self.videos=partition(self.catalog)
        self.text=read(ART/'query-index.json')
        with np.load(ART/'queries.npz') as f:
            self.queries=torch.cat([F.normalize(torch.from_numpy(f[k]).float()) for k in ('sig','qwen')],1)
        self.registration=sha(ART/'freeze.json') if (ART/'freeze.json').exists() else None
        self.checked=set()
        self.seal=None

    @lru_cache(3)
    def shard(self,video):
        if self.seal is None:
            self.seal=read(ROOT/'complete.json')
            require(self.seal['registration']==self.registration,'Incomplete or stale features')
        if video not in self.checked:
            require(self.seal['receipts'][video]==sha(ROOT/(video+'.json')),'Feature receipt changed')
            validate_video(video,self.registration,self.videos[video],self.catalog)
            self.checked.add(video)
        data=np.load(ROOT/(video+'.npy'),mmap_mode='r')
        return data,offsets(self.videos[video],self.catalog)

    def features(self,u,tag,device,fixture=None):
        row=self.rows[u]
        n=len(row['ids'])
        ix=self.index[u]
        perm=sorted(range(n),key=lambda j:order(f'storage/{tag}/{u}',j))
        ids=[row['ids'][j] for j in perm]
        if fixture is None:
            data,spans=self.shard(row['video'])
            blocks=[data[slice(*spans[c])] for c in ids]
        else:
            blocks=[fixture(c,self.catalog[c]['count']) for c in ids]
        spans=[len(x) for x in blocks]
        maxlen=max(spans)
        raw=np.zeros((n,maxlen,5,1152),dtype=np.float16)
        for j,x in enumerate(blocks):
            raw[j,:len(x)]=x
        lengths=torch.tensor(spans)[:,None]
        t=torch.arange(maxlen)[None,:]
        feats=dict(images=F.normalize(torch.from_numpy(raw).to(device,dtype=torch.float32),dim=-1),
                   time=t/(lengths-1).clamp_min(1),valid=t<lengths,queries=self.queries[self.text[u]],
                   meta=self.meta[ix,perm],caption=F.normalize(self.captions[ix,perm].float()),
                   rank=torch.tensor(perm))
        return {k:v.to(device) for k,v in feats.items()}

def canonical(model,bank,u,tag,device):
    f=bank.features(u,tag,device)
    return model(f)[f['rank'].argsort()]

def batches(items,n):
    for i in range(0,len(items),n):
        yield items[i:i+n]

def epoch(model,opt,uids,loss_fn):
    model.train()
    for batch in batches(uids,8):
        opt.zero_grad(set_to_none=True)
        for u in batch:
            loss=loss_fn(u)
            require(torch.isfinite(loss).item(),'Nonfinite S2 loss')
            (loss/len(batch)).backward()
        opt.step()

def save_state(name,model):
    path=ART/'s2'/(name+'.pt')
    write_binary(path,lambda f:torch.save(model.state_dict(),f))
    return sha(path)

def load_model(name,device):
    fit=read(ART/'s2/fit.json')
    require(fit['registration']==sha(ART/'freeze.json') and fit['features']==sha(ROOT/'complete.json'),'Stale S2 fit')
    path=ART/'s2'/(name+'.pt')
    require(sha(path)==fit['weights'][name],'Checkpoint mismatch')
    model=Selector(*fit['cosine']).to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return model.eval()

def train(device):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    bank=Bank('train')
    held=set(read(ART/'allocation.json')['selection_videos'])
    eligible=[u for u,r in bank.rows.items() if r['gold']]
    fit=[u for u in eligible if bank.rows[u]['video'] not in held]
    val=[u for u in eligible if bank.rows[u]['video'] in held]
    x=torch.cat([bank.meta[bank.index[u],:len(bank.rows[u]['ids']),0] for u in fit]).double()
    stats=[x.mean().item(),x.std(unbiased=False).item()]
    model=Selector(*stats).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    def loss(u,tag):
        z=canonical(model,bank,u,tag,device)
        gold=torch.zeros_like(z,dtype=torch.bool)
        gold[bank.rows[u]['gold']]=True
        return clue_loss(z,gold)
    selected=None
    scores=[]
    for i in (1,2):
        epoch(model,opt,sorted(fit,key=lambda u:order(f'fit/{i}',u)),lambda u:loss(u,str(i)))
        model.eval()
        with torch.inference_mode():
            metric=mean(loss(u,'validation').item() for u in sorted(val))
        scores.append(metric)
        if selected is None or metric<scores[selected-1]:
            selected=i
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    hashes={'clue':save_state('clue',model)}
    labels=pilot_labels(bank.rows)
    require(all(bank.rows[u]['video'] not in held for u in labels),'Held-out video in replay')
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.00003,weight_decay=.01)
    with torch.no_grad():
        anchor={u:distribution(canonical(model,bank,u,'replay',device))[2].detach() for u in labels}
    def replay(u):
        z=canonical(model,bank,u,'replay',device)
        logmass=distribution(z)[2]
        kl=(logmass.exp()*(logmass-anchor[u])).sum()
        return pref_loss(z,list(labels[u]['scores'].values()))+.02*kl
    epoch(model,opt,sorted(labels,key=lambda u:order('replay',u)),replay)
    hashes['replay']=save_state('replay',model)
    locked_json(ART/'s2/fit.json',dict(registration=bank.registration,weights=hashes,features=sha(ROOT/'complete.json'),held_loss=scores,
                selected_epoch=selected,fit_questions=len(fit),held_questions=len(val),cosine=stats,replay_labels=1536))

def run(card):
    from regions import check_card
    check_card(card)
    verify_registration()
    start=monotonic()
    if not (ART/'s2/fit.json').exists():
        train('cuda:0')
    bank=Bank('open')
    require(len(bank.rows)==231,'Open census')
    picks,probabilities,warm_seconds={},{},{}
    for name in ('clue','replay'):
        model=load_model(name,'cuda:0')
        picks[name]={}
        probabilities[name]={}
        torch.cuda.synchronize()
        tick=monotonic()
        with torch.inference_mode():
            for u in sorted(bank.rows):
                z=canonical(model,bank,u,'deployment','cuda:0')
                p,_,_,q=distribution(z)
                probabilities[name][u]=dict(softmax=p.tolist(),inclusion=q.tolist())
                picks[name][u]=sorted(greedy(z,torch.arange(len(z),device=z.device)).tolist())
        torch.cuda.synchronize()
        warm_seconds[name]=monotonic()-tick
    prob=ART/'s2/open-probabilities.json'
    locked_json(prob,probabilities)
    path=ART/'s2/picks.json'
    locked_json(path,picks)
    locked_json(ART/'s2/picks-freeze.json',dict(registration=bank.registration,picks=sha(path),probabilities=sha(prob),
                fit=sha(ART/'s2/fit.json'),weights=read(ART/'s2/fit.json')['weights']))
    timing=ART/'s2/timing.json'
    if not timing.exists():
        totals=read(ROOT/'complete.json')['seconds']
        charge=sum(totals[v] for v in {r['video'] for r in bank.rows.values()})
        save(timing,dict(gpu=card,seconds=monotonic()-start,warm_open_selector_seconds=warm_seconds,
                         cold_open_feature_seconds=charge))

def frozen_picks():
    packet=read(ART/'s2/picks-freeze.json')
    require(packet['registration']==sha(ART/'freeze.json') and packet['picks']==sha(ART/'s2/picks.json')
            and packet['fit']==sha(ART/'s2/fit.json'),'Open picks are not frozen')
    return read(ART/'s2/picks.json')
