"""One ragged question per forward; clip and frame masks are explicit."""
import torch
from torch import nn
import torch.nn.functional as F

class Selector(nn.Module):
    def __init__(self,mean,sd):
        super().__init__()
        if sd<=0:
            raise ValueError('Cosine standard deviation must be positive')
        self.register_buffer('center',torch.tensor(float(mean),dtype=torch.float64))
        self.register_buffer('scale',torch.tensor(float(sd),dtype=torch.float64))
        self.image=nn.Linear(1152,192)
        self.time=nn.Linear(1,192)
        self.kind=nn.Parameter(torch.zeros(5,192))
        self.query=nn.Linear(3712,192)
        self.cross=nn.MultiheadAttention(192,6,batch_first=True,dropout=0)
        self.clip=nn.Linear(192*2+2560+4,192)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(192,6,384,dropout=0,batch_first=True,
                                                              activation='gelu',norm_first=True) for _ in range(2))
        self.head=nn.Linear(192,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,f):
        mask=f['valid']
        live=mask.any(-1)
        # Avoid all-masked attention on padded clips; discard them at clip level.
        safe=mask.clone()
        safe[~live,0]=True
        x=self.image(f['images'])+self.time(f['time'][...,None])[:,:,None,:]+self.kind
        q=self.query(f['queries']).expand(len(x),-1,-1)
        states=self.cross(q,x.flatten(1,2),x.flatten(1,2),
                          key_padding_mask=~safe.repeat_interleave(5,dim=1),need_weights=False)[0]
        states=self.clip(torch.cat((states[:,0],states[:,1:].mean(1),f['caption'],f['meta']),dim=1))[None]
        for layer in self.layers:
            states=layer(states,src_key_padding_mask=~live[None])
        prior=(f['meta'][:,0].double()-self.center)/self.scale
        return (prior+self.head(states[0]).flatten()).masked_fill(~live,-torch.inf)

def distribution(z,temperature=1.):
    """Unordered two-draw Plackett–Luce mass in log space, including sharp priors."""
    live=torch.isfinite(z)
    idx=live.nonzero().flatten()
    x=z[idx].double()/temperature
    logp=x.log_softmax(0)
    p=z.new_zeros(z.shape,dtype=torch.float64).scatter(0,idx,logp.exp())
    pairs=torch.triu_indices(len(x),len(x),1,device=x.device)
    if len(x)<2:
        return p,idx[pairs],x[:0],p
    excl=x.expand(len(x),-1).masked_fill(torch.eye(len(x),device=x.device,dtype=torch.bool),-torch.inf).logsumexp(1)
    i,j=pairs
    logmass=torch.logaddexp(logp[i]+x[j]-excl[i],logp[j]+x[i]-excl[j])
    mass=logmass.exp()
    return p,idx[pairs],logmass,p.new_zeros(p.shape).scatter_add(0,idx[pairs].flatten(),mass.repeat(2))

def clue_loss(z,gold):
    idx=torch.isfinite(z)
    if not (gold&idx).any():
        raise ValueError('Clue loss requires a positive question')
    _,pairs,logmass,_=distribution(z)
    hit=gold[pairs].any(0)
    cover=-logmass[hit].logsumexp(0) if pairs.shape[1] else z[idx].sum()*0
    return cover-.25*z[idx].log_softmax(0)[gold[idx]].mean()

def pref_loss(z,scores):
    pairs=torch.tensor([s['pair'] for s in scores],device=z.device)
    r=z.new_tensor([s['gold_logp'] for s in scores])
    i,j=torch.triu_indices(len(r),len(r),1,device=z.device)
    d=r[i]-r[j]
    eligible=d.abs()>.11
    if not eligible.any():
        return z.sum()*0
    u=z[pairs].sum(1)
    return (((d.abs()-.11)/.25).clamp(0,1)*F.softplus(-d.sign()*(u[i]-u[j])))[eligible].mean()

def greedy(z,ranks,k=2):
    ordered=torch.argsort(ranks,stable=True)
    ordered=ordered[torch.isfinite(z[ordered])]
    return ordered[torch.argsort(z[ordered],descending=True,stable=True)[:k]]

def draw(z,t,count,generator):
    noise=torch.empty((count,len(z)),dtype=torch.float64,device=z.device).exponential_(generator=generator)
    return (z.double()/t-noise.log()).topk(min(2,int(z.isfinite().sum())),dim=-1).indices.sort(dim=-1).values
