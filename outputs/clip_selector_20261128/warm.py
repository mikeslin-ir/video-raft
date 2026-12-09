"""CPU annotation warm start. Validation gold-hit chooses the earliest best epoch."""
from envstudy import ART as HERE, config, save
import argparse
import os
from envstudy import read,sha
import torch
from torch import nn
from torch.nn import functional as F
from features32 import Data, prepare
from grpo_selector import EvidencePolicy

torch.set_num_threads(min(torch.get_num_threads(), 4))


class Policy(EvidencePolicy):
    def __init__(self, dim, width):
        super().__init__(dim, width)
        del self.selected
        self.rank = nn.Embedding(32, width)
        nn.init.normal_(self.rank.weight, std=.02)
        self.encoder.enable_nested_tensor = False
        self.encoder.use_nested_tensor = False

    def forward(self, query, clips, meta, valid):
        tokens = self.clip(clips) + self.metadata(meta) + self.rank(torch.arange(clips.size(1)))
        padding = ~F.pad(valid, (1,0), value=True)
        hidden = self.encoder(torch.cat([self.query(query)[:,None], tokens], 1), src_key_padding_mask=padding)
        return self.score(hidden[:,1:]).squeeze(-1).masked_fill(~valid, -torch.inf)


def ranking_loss(scores, gold, valid):
    eligible = gold.any(1)
    if not eligible.any():
        return None
    s, g, v = scores[eligible], gold[eligible], valid[eligible]
    ce = -s.log_softmax(-1).masked_fill(~g, 0).sum(1) / g.sum(1)
    pairs = g[:,:,None] & (v & ~g)[:,None,:]
    finite = s.masked_fill(~v, 0)
    losses = F.softplus(finite[:,None,:] - finite[:,:,None]).masked_fill(~pairs, 0)
    return (ce + .5 * losses.sum((1,2)) / pairs.sum((1,2)).clamp_min(1)).mean()


@torch.no_grad()
def hits(model, data):
    total = 0
    for ix in torch.arange(len(data.uids)).split(32):
        scores = model(*data.inputs(ix))
        picks = scores.argsort(descending=True, stable=True)[:,:8]
        total += data.gold[ix].gather(1,picks).any(1).sum().item()
    return dict(n=len(data.uids), warm=total, retriever=int(data.gold[:,:8].any(1).sum()))


def warm_dir(seed, K):
    return HERE / 'runs' / (f'warm-s{seed}' + ('' if K == 32 else f'-k{K}'))


def checkpoint(path, model, **extra):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(state=model.state_dict(), **extra), tmp)
    tmp.replace(path)


def initialization(cfg):
    return dict(seed=cfg['seed'],K=cfg['K'],width=cfg['width'],lr=3e-4,batch=32,
                patience=cfg['warm_patience'],epochs=min(30,cfg['warm_epochs']),
                features={s:sha(HERE/f'features-{s}.pt') for s in ('train','val','test')})


def completed(seed,cfg):
    out=warm_dir(seed,cfg['K'])
    path=out/'complete.json'
    if not path.exists():
        return False
    expected=dict(initialization=initialization(cfg),weights=sha(out/'best.pt'),result=sha(out/'result.json'))
    if read(path)!=expected:
        raise ValueError(f'Warm checkpoint inputs or settings changed: {out}')
    return True


def run(seed, cfg):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run warm start with CUDA_VISIBLE_DEVICES=""')
    cfg=dict(cfg,seed=seed)
    torch.manual_seed(seed)
    prepare()
    if completed(seed,cfg):
        return
    K = cfg['K']
    out = warm_dir(seed,K)
    out.mkdir(parents=True, exist_ok=True)
    train, val = [Data(s,K) for s in ('train','val')]
    model = Policy(train.q.size(1),cfg['width'])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    history, best, epoch_best = [], -1, 0
    signature=initialization(cfg)
    latest=out/'latest.pt'
    start_epoch, completed_batches, order=1,0,None
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['signature']!=signature:
            raise ValueError('Warm resume inputs changed')
        model.load_state_dict(state['state'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        start_epoch,completed_batches,order=state['epoch'],state['batch'],state['order']
        best,epoch_best,history=state['best'],state['epoch_best'],state['history']
    for epoch in range(start_epoch,min(30,cfg['warm_epochs'])+1):
        model.train()
        if order is None:
            order=torch.randperm(len(train.uids))
        for batch,ix in enumerate(order.split(32),1):
            if batch<=completed_batches:
                continue
            loss = ranking_loss(model(*train.inputs(ix)),train.gold[ix],train.valid[ix])
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            checkpoint(latest,model,opt=opt.state_dict(),rng=torch.get_rng_state(),signature=signature,
                       epoch=epoch,batch=batch,order=order,best=best,epoch_best=epoch_best,history=history)
        order,completed_batches=None,0
        model.eval()
        result = hits(model,val)
        history.append(result)
        print('epoch',epoch,result,flush=True)
        if result['warm'] > best:
            best, epoch_best = result['warm'], epoch
            checkpoint(out/'best.pt',model,epoch=epoch,seed=seed,K=K,width=cfg['width'])
        if epoch - epoch_best >= cfg['warm_patience']:
            break
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True)['state'])
    report = dict(seed=seed,K=K,width=cfg['width'],best_epoch=epoch_best,history=history,
                  validation=hits(model,val),test=hits(model,Data('test',K)))
    print(report, flush=True)
    save(out/'result.json',report)
    save(out/'complete.json',dict(initialization=signature,weights=sha(out/'best.pt'),result=sha(out/'result.json')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    run(args.seed,config())
