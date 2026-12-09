"""Distributed snapshot, single-pass selector updates, and immutable block commits."""
from time import monotonic
from statistics import mean
import torch
import torch.distributed as dist
from paths_b import ART, locked_json, order, read, require, sha, write_binary
from selector import clue_loss, distribution, greedy
from signal_b import calibrate
from train_b import Bank, batches, canonical, load_model
from online.freeze import LEDGER
from online.policy import (DRAWS, SCALE, diagnostics, draw_menus, kl, pg, preference,
                           preference_examples, stop_update)

def block_root(i, control=False):
    return ART/('control' if control else 's4' if i<=6 else 's5')/f'block{i:02d}'

def source(i, control):
    return block_root(i-1,control)/'state.pt' if i>1 else ART/'s2/clue.pt'

def tensor(values):
    return torch.tensor(values,dtype=torch.float64)

def draw_rng(state=None):
    rng = torch.Generator().manual_seed(42)
    if state is not None:
        rng.set_state(torch.as_tensor(state,dtype=torch.uint8))
    return rng

def state_identity(i,control):
    data = block_root(i)
    return dict(amendment=sha(LEDGER),block=i,control=control,parent=sha(source(i,control)),
                acquired=sha(data/'acquired.json'),policy=sha(data/'policy.json'),
                replay=sha(block_root(i-1)/'acquired.json') if i>1 else None)

def committed(i,control):
    root = block_root(i,control)
    require((root/'complete.json').is_file(),f'Required completed block is missing: {root}')
    receipt = read(root/'complete.json')
    require(receipt['identity']==state_identity(i,control) and receipt['state']==sha(root/'state.pt'),
            'Block checkpoint lineage mismatch')
    state = torch.load(root/'state.pt',map_location='cpu',weights_only=True)
    for field in ('identity','metrics','T'):
        require(receipt[field]==state[field],f'Block receipt {field} disagrees with verified state')
    return receipt

def finish(i,control):
    root = block_root(i,control)
    if (root/'complete.json').exists():
        return committed(i,control)
    # A crash after the atomic state write only needs to publish the receipt.
    saved = torch.load(root/'state.pt',map_location='cpu',weights_only=True)
    require(saved['identity']==state_identity(i,control),'Orphan checkpoint provenance')
    receipt = dict(identity=saved['identity'],state=sha(root/'state.pt'),metrics=saved['metrics'],T=saved['T'])
    locked_json(root/'complete.json',receipt)
    return receipt

def restore(i,control,device):
    model = load_model('clue',device)
    opt = torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    rng = draw_rng()
    if i>1:
        committed(i-1,control)
        state = torch.load(source(i,control),map_location='cpu',weights_only=True)
        model.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        rng = draw_rng(state['draw_rng'])
        torch.set_rng_state(state['cpu_rng'][dist.get_rank()])
        if torch.device(device).type=='cuda':
            torch.cuda.set_rng_state(state['cuda_rng'][dist.get_rank()],device)
    return model,opt,rng

def gather(value):
    parts = [None]*dist.get_world_size()
    dist.all_gather_object(parts,value)
    return parts

@torch.no_grad()
def logits_for(model,bank,uids,tag,device):
    part = {u:canonical(model,bank,u,tag,device).tolist()
            for u in uids[dist.get_rank()::dist.get_world_size()]}
    return {u:z for shard in gather(part) for u,z in shard.items()}

def snapshot(root,i,block,device):
    model,_,rng = restore(i,False,device)
    bank = Bank('train')
    old = logits_for(model,bank,block['uids'],f'online/{i}',device)
    clue = old if i==1 else logits_for(load_model('clue',device),bank,block['uids'],f'online/{i}',device)
    if dist.get_rank()==0:
        logits = {u:tensor(z) for u,z in old.items()}
        cal = calibrate(logits)
        draws = draw_menus(block,logits,cal['T'],rng)
        locked_json(root/'policy.json',dict(amendment=sha(LEDGER),parent=sha(source(i,False)),block=i,
                    old=old,clue=clue,draws=draws,draw_rng=rng.get_state().tolist(),**cal))

def prep(rows,include_draws):
    return {u:preference_examples(r['menu'],r['scores'],r['matched'],include_draws) for u,r in rows.items()}

def draw_metrics(rows,policy):
    histogram = {str(n):0 for n in range(1,5)}
    greedy_rewards,draw_rewards = [],[]
    for u,row in rows.items():
        menu,scores = row['menu'],row['scores']
        distinct = len({tuple(menu[a]) for a in DRAWS})
        histogram[str(distinct)] += 1
        draw_rewards.append([scores[a]['gold_logp'] for a in DRAWS])
        z = tensor(policy['old'][u])
        greedy_pair = sorted(greedy(z,torch.arange(len(z))).tolist())
        for arm,pair in menu.items():
            if pair==greedy_pair:
                greedy_rewards.append(scores[arm]['gold_logp'])
                break
    rewards = tensor(draw_rewards)
    gaps = rewards - (rewards.sum(1,keepdim=True)-rewards)/3
    abs_adv = gaps.abs()/SCALE
    median,p90 = torch.quantile(abs_adv,tensor([.5,.9])).tolist()
    return dict(realized_distinct_mean=sum(int(n)*count for n,count in histogram.items())/len(rows),
                realized_distinct_histogram=histogram,expected_distinct=policy['expected_distinct'],
                expected_overlap=policy['expected_overlap'],abs_advantage_median=median,
                abs_advantage_p90=p90,abs_advantage_max=abs_adv.max().item(),
                fraction_loo_gap_le_0_11=(gaps.abs()<=.11).double().mean().item(),
                greedy_scored_questions=len(greedy_rewards),
                mean_reward_greedy=mean(greedy_rewards) if greedy_rewards else None,
                mean_reward_draws=rewards.mean().item(),
                fraction_draws_above_question_mean=(rewards>rewards.mean(1,keepdim=True)).double().mean().item())

def fit_block(root,i,block,control,device):
    start = monotonic()
    model,opt,_ = restore(i,control,device)
    data = block_root(i)
    policy = read(data/'policy.json')
    require(policy['parent']==sha(source(i,False)) and policy['amendment']==sha(LEDGER) and policy['block']==i,
            'Stale snapshot')
    acquired = read(data/'acquired.json')
    require(acquired['policy']==sha(data/'policy.json'), 'Scores for another snapshot')
    rows = acquired['rows']
    require(set(block['uids'])==rows.keys()==policy['old'].keys(), 'Block population')
    bank = Bank('train')
    uids = sorted(block['uids'],key=lambda u:order(f'update/{i}',u))
    prefs = prep(rows,control)
    previous = read(block_root(i-1)/'acquired.json')['rows'] if i>1 else {}
    replay = sorted(previous,key=lambda u:order(f'older/{i}',u))
    prefs.update(prep(previous,True))
    rank,size = dist.get_rank(),dist.get_world_size()
    t = policy['T']
    def mass(values):
        return {u:distribution(tensor(z).to(device),t)[2] for u,z in values.items()}
    old = mass(policy['old']) if not control else {}
    clue = mass(policy['clue']) if not control else {}
    steps,processed,history = 0,0,[]
    all_batches = list(batches(uids,8))
    model.train()
    for b,current in enumerate(all_batches):
        older = replay[b*len(replay)//len(all_batches):(b+1)*len(replay)//len(all_batches)]
        positives = sum(bool(bank.rows[u]['gold']) for u in current)
        eligible = sum(bool(prefs[u]) for u in current+older)
        opt.zero_grad(set_to_none=True)
        for pos in range(rank,len(current)+len(older),size):
            fresh = pos < len(current)
            u = current[pos] if fresh else older[pos-len(current)]
            if not fresh and not prefs[u]:
                continue
            z = canonical(model,bank,u,f'online/{i}',device)
            loss = z.sum()*0
            if fresh:
                if not control:
                    loss = pg(z,old[u],clue[u],t,rows[u]['menu'],rows[u]['scores'])/len(current)
                if bank.rows[u]['gold']:
                    gold = torch.zeros_like(z,dtype=torch.bool)
                    gold[bank.rows[u]['gold']] = True
                    loss = loss + .10*clue_loss(z/t,gold)/positives
            if prefs[u]:
                loss = loss + .25*preference(z,prefs[u])/eligible
            require(torch.isfinite(loss).item(),'Nonfinite selector loss')
            loss.backward()
        for param in model.parameters():
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad)
        opt.step()
        steps += 1
        processed += len(current)
        if not control:
            with torch.no_grad():
                subtotal = torch.zeros((),device=device,dtype=torch.float64)
                for u in uids[rank::size]:
                    z = canonical(model,bank,u,f'online/{i}',device)
                    subtotal += kl(old[u],distribution(z,t)[2])
                dist.all_reduce(subtotal)
                history.append(subtotal.item()/len(uids))
            if stop_update(history[-1]):
                break
    metrics = dict(steps=steps,updated_questions=processed,kl_by_step=history,
                   stopped=bool(history and stop_update(history[-1])))
    if i==6 and not control:
        final = logits_for(model,bank,uids,f'online/{i}',device)
        metrics['diversity'] = diagnostics({u:tensor(z) for u,z in final.items()},t)
    if torch.device(device).type=='cuda':
        torch.cuda.synchronize(device)
    metrics['wall_seconds'] = max(gather(monotonic()-start))
    cpu_rng = gather(torch.get_rng_state())
    cuda_rng = gather(torch.cuda.get_rng_state(device)) if torch.device(device).type=='cuda' else []
    if rank==0:
        if not control:
            metrics.update(draw_metrics(rows,policy),final_kl=history[-1])
        checkpoint = dict(identity=state_identity(i,control),weights=model.state_dict(),optimizer=opt.state_dict(),
                          T=t,draw_rng=draw_rng(policy['draw_rng']).get_state(),cpu_rng=cpu_rng,
                          cuda_rng=cuda_rng,metrics=metrics)
        write_binary(root/'state.pt',lambda f:torch.save(checkpoint,f))

def open_ranking(root,i,control,device):
    start = monotonic()
    receipt = committed(i,control)
    state = torch.load(block_root(i,control)/'state.pt',map_location='cpu',weights_only=True)
    bank = Bank('open')
    model = load_model('clue',device)
    model.load_state_dict(state['weights'])
    z = logits_for(model,bank,sorted(bank.rows),'deployment',device)
    if dist.get_rank()==0:
        ranking = {u:greedy(tensor(x),torch.arange(len(x)),4).tolist() for u,x in z.items()}
        locked_json(root/'ranking.json',dict(state=receipt['state'],rank=ranking,wall_seconds=monotonic()-start))

def phase(task,root,i,control=False):
    torch.manual_seed(42)
    device = 'cuda:0'
    if task=='ranking':
        return open_ranking(root,i,control,device)
    block = read(ART/'allocation.json')['blocks'][i-1]
    if task=='snapshot':
        snapshot(root,i,block,device)
    else:
        require(task=='update','Unknown selector phase')
        fit_block(root,i,block,control,device)
