"""Width-32 option-equivariant encoder and symmetric unordered-pair decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from features_u import FIELDS

def mlp(n,width,out):
    return nn.Sequential(nn.Linear(n,width),nn.GELU(),nn.Linear(width,out))

def symmetric(a,b):
    return torch.cat([a+b,(a-b).abs(),a*b],dim=-1)

class Utility(nn.Module):
    def __init__(self,mode='main',sig_dim=1152,q_dim=2560):
        super().__init__()
        if mode not in ('main','masked','rank','additive','shuffled'):
            raise ValueError(mode)
        self.mode = mode
        d = 32
        self.sig = nn.Linear(sig_dim,d)
        self.qwen = nn.Linear(q_dim,d)
        self.frame_time = nn.Linear(1,d)
        self.clip_time = nn.Linear(2,d)
        self.query = mlp(3*d,d,d)
        self.temporal = nn.TransformerEncoderLayer(d,4,2*d,dropout=0,batch_first=True)
        self.context = nn.TransformerEncoderLayer(d,4,2*d,dropout=0,batch_first=True)
        self.option = mlp(2*d+3,d,d)
        self.evidence = nn.Linear(d,1)
        self.rank = nn.Linear(2,d) if mode=='rank' else None
        self.pair_option = mlp(3*(d+1),d,d)
        self.pair = mlp(4*d+3,d,1)
        self.member = mlp(d,d,1)
        self.keep_bias = nn.Parameter(torch.zeros(()))

    def forward(self,f):
        if set(f)!=FIELDS:
            raise ValueError(f'Unexpected model input fields {set(f)^FIELDS}')
        valid = f['valid']
        n = len(valid)
        if not (2<=n<=32 and valid.any(1).all() and f['keep'].sum()==2):
            raise ValueError('Invalid pool, frame mask or KEEP identity')
        # Each call carries only genuine candidates and options. Only frames are padded.
        text = self.qwen(f['qwen']) + self.sig(f['sig'])
        count = (len(text)-1)//2
        stem = text[0].expand(count,-1)
        query = self.query(torch.cat([stem,text[1:count+1],text[count+1:]],-1))
        clips = self.qwen(f['caption'])+self.clip_time(f['clip_time'])
        if self.rank is not None:
            clips = clips+self.rank(f['rank_score'])
        if self.mode=='masked':
            obs = torch.zeros_like(clips[:,None]+query[None])
            cos = clips.new_zeros(n,count,3)
        else:
            frames = self.temporal(self.sig(f['frames'])+self.frame_time(f['frame_time'][...,None]),
                                   src_key_padding_mask=~valid)
            att = ((query@frames.transpose(1,2))/32**.5).masked_fill(~valid[:,None],-torch.inf).softmax(-1)
            obs = att@frames
            sims = f['frames']@f['sig'].T
            per_option = torch.stack([sims[:,:,:1].expand(-1,-1,count),sims[:,:,1:1+count],sims[:,:,1+count:]],-1)
            cos = torch.einsum('nof,nfok->nok',att,per_option)
        h = self.option(torch.cat([obs,query.expand(n,-1,-1),cos],-1))
        clip = self.context((clips+h.mean(1))[None])[0]
        pairs = torch.triu_indices(n,n,1,device=clip.device).T
        i,j = pairs.T
        if self.mode=='additive':
            member = self.member(clip).flatten()
            score = member[i]+member[j]
        else:
            raw = self.evidence(h)
            option = torch.cat([h,raw-raw.mean(1,keepdim=True)],-1)
            pooled = self.pair_option(symmetric(option[i],option[j])).mean(1)
            gap = (f['clip_time'].mean(1)[i]-f['clip_time'].mean(1)[j]).abs()
            counts = valid.sum(1).to(clip.dtype)/30
            stats = torch.stack([gap,counts[i]+counts[j],(counts[i]-counts[j]).abs()],-1)
            score = self.pair(torch.cat([symmetric(clip[i],clip[j]),pooled,stats],-1)).flatten()
        return pairs,score+self.keep_bias*(f['keep'][i]&f['keep'][j])

def menu_scores(pairs,scores,menu):
    lookup = {tuple(p):i for i,p in enumerate(pairs.tolist())}
    return scores[[lookup[tuple(sorted(p))] for p in menu]]

def objective(scores,gold,correct):
    loss = -(gold.softmax(0)*scores.log_softmax(0)).sum()
    discord = correct[:,None]>correct[None,:]
    if discord.any():
        loss = loss+F.softplus((scores[None,:]-scores[:,None])[discord]).mean()
    return loss

def best(model,f):
    with torch.inference_mode():
        pairs,scores = model(f)
        return pairs[scores.argmax()].tolist()
