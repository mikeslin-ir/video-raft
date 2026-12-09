"""One-GPU evidence SFT. The queue calls run_training with an admitted device."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import time
from pathlib import Path
import random
from types import SimpleNamespace

from study import HERE, META, ORIGINAL, dataset, read, reference_folder, save
from transformers import TrainerCallback
from options import label_ids, permute
from VTS.code.utils.frame_inference import saved_frame_timestamps
from VTS.code.utils.frame_training import FrameAnswerCollator, load_training_backend, prepare_frame_records
from VTS.code.utils.answer_training import AnswerOnlyTrainer
from VTS.code.utils.supervision import check_disjoint
import torch
import torch.nn.functional as F


def recipe(name):
    return SimpleNamespace(**read(HERE/'configs'/f'{name}.json'))


def records(row, args):
    return prepare_frame_records(args, [row], [])[0][0]


def ordered(items):
    return [dict(c, round=1, round_rank=i, evidence_id=f'E{i}') for i,c in enumerate(items,1)]


class EvidenceBank:
    def __init__(self):
        with (HERE/'inputs/train_clips.jsonl').open() as f:
            self.clips = {c['clip_id']:c for c in map(json.loads,f)}
        self.ranks = read(HERE/'inputs/train_negatives.json')
        self.oracle = {r['uid']:r['evidence'] for r in dataset('TG')}
        for item in read(META/'training_evidence_exceptions.json'):
            assert len(self.oracle[item['uid']]) == item['training_gold_displayed']

    def sample(self, row, rng):
        uid = row['uid']
        branch = rng.choice(('gold','mixed','retrieved'))
        if branch == 'retrieved':
            return branch,row['evidence']
        gold = list(self.oracle[uid])
        if branch == 'mixed':
            gold += [self.clips[i] for i in rng.sample(self.ranks[uid],rng.randint(3,7))]
        rng.shuffle(gold)
        return branch,ordered(gold)

    def negative(self, row, positive):
        gold = set(row['gold_evidence_ids'])
        retained = {e['clip_id'] for e in positive} - gold
        refill = (i for i in self.ranks[row['uid']] if i not in retained and i not in gold)
        return ordered([self.clips[next(refill)] if e['clip_id'] in gold else e for e in positive])


@lru_cache(maxsize=None)
def frame_tokens(path, max_pixels):
    from PIL import Image
    from qwen_vl_utils.vision_process import smart_resize
    with Image.open(path) as image:
        width, height = image.size
    # Qwen3-VL merges 2x2 16-pixel patches per decoder visual token.
    height, width = smart_resize(height, width, 32, min_pixels=4096, max_pixels=max_pixels)
    return height * width // 1024


def visual_tokens(evidence, args):
    return sum(frame_tokens(path,args.image_max_pixels) for clip in evidence for path in clip['frame_paths'])


@lru_cache(maxsize=None)
def jpeg_second(path):
    # Use only the displayed filename, even when other timestamp metadata exists.
    return saved_frame_timestamps({'frame_paths': [path]})[0]


def grounding_flags(row, evidence):
    gold = set(row.get('gold_evidence_ids') or ())
    has_gold = any(clip['clip_id'] in gold for clip in evidence)
    intervals = row.get('clue_intervals') or ()
    clue_visible = any(lo <= second <= hi for clip in evidence
                       for second in map(jpeg_second, clip['frame_paths']) for lo, hi in intervals)
    return has_gold, clue_visible


@dataclass
class EvidenceDraw:
    positive: dict
    order: list
    has_gold: bool
    clue_visible: bool
    negative: dict | None = None
    blind: dict | None = None
    tokens: int = 0
    resamples: int = 0
    branch: str = 'retrieved'

    @property
    def grounded(self):
        return self.has_gold and self.clue_visible


def sample_draw(row, args, bank, rng):
    f30 = getattr(args, 'frames_per_clip', None) == 30
    if f30:
        from f30_inputs import displayed
    display = row
    order = list(range(len(row['options'])))
    if args.permute:
        rng.shuffle(order)
        display = permute(row, order)
    if not args.mixture:
        evidence = displayed(row['evidence']) if f30 else row['evidence']
        if args.shuffle_retrieved:
            evidence = list(evidence)
            rng.shuffle(evidence)
            evidence = ordered(evidence)
        return EvidenceDraw(dict(display,evidence=evidence),order,*grounding_flags(row,evidence),
                            tokens=visual_tokens(evidence,args) if f30 else 0)

    # Keep the UID and option permutation fixed while redrawing the mixture.
    # Fail explicitly for an impossible custom cap instead of returning an oversize draw.
    for rejected in range(1024):
        branch, evidence = bank.sample(row, rng)
        if f30:
            evidence = displayed(evidence)
        has_gold, clue_visible = grounding_flags(row,evidence)
        negative = bank.negative(row,evidence) if args.contrastive and has_gold and clue_visible else []
        if f30 and negative:
            negative = displayed(negative)
        cost = visual_tokens(evidence,args) + visual_tokens(negative,args)
        if cost <= args.visual_token_budget:
            blind = dict(row,evidence=[],retriever='simple',gold_evidence_ids=None) if args.contrastive else None
            return EvidenceDraw(dict(display,evidence=evidence), order, has_gold, clue_visible,
                                dict(display,evidence=negative) if negative else None,
                                blind,cost,rejected,branch)
    raise ValueError(f"{row['uid']}: no admissible mixture in 1024 draws at budget {args.visual_token_budget}")


def draw(row, args, bank, rng=random):
    item = sample_draw(row,args,bank,rng)
    return item.positive,item.negative,item.blind


def two_epoch_draws(rows, args, bank):
    return {(epoch,row['uid']):sample_draw(row,args,bank,random.Random(f"{args.seed}/{epoch}/{row['uid']}"))
            for epoch in range(int(args.epochs)) for row in rows}


def draw_statistics(draws, args):
    items = draws.values()
    affected = sum(d.resamples > 0 for d in items)
    retries = sum(d.resamples for d in items)
    arm_counts = {arm: {'grounded': 0, 'ungrounded': 0} for arm in ('gold','mixed','retrieved')}
    all_uids, grounded_uids = set(), set()
    for (_, uid), item in draws.items():
        arm_counts[item.branch]['grounded' if item.grounded else 'ungrounded'] += 1
        all_uids.add(uid)
        if item.grounded:
            grounded_uids.add(uid)
    return dict(seed=args.seed,epochs=args.epochs,visual_token_budget=getattr(args,'visual_token_budget',None),
                accepted_draws=len(items),resampled_draws=affected,rejected_proposals=retries,
                resampled_draw_fraction=affected/len(items),rejected_proposal_fraction=retries/(len(items)+retries),
                max_visual_tokens=max(d.tokens for d in items),
                mean_positive_clips=sum(len(d.positive['evidence']) for d in items)/len(items),
                accepted_branches={arm:sum(counts.values()) for arm,counts in arm_counts.items()},
                grounding_by_arm=arm_counts, unique_uids=len(all_uids),
                uids_never_grounded=len(all_uids-grounded_uids))


def largest_draws(draws, steps):
    if not 1 <= steps <= len(draws):
        raise ValueError(f'smoke steps must be between 1 and {len(draws)}')
    return sorted(draws,key=lambda key: -draws[key].tokens)[:steps]


class DrawCollator:
    def __init__(self, args, encoder, bank=None, reference=None):
        self.args, self.encoder, self.bank, self.reference = args,encoder,bank,reference

    def encode(self, row):
        return self.encoder([records(row,self.args)])

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError('recipes require microbatch size one')
        row = rows[0]
        if row['split'] == 'validation':
            if getattr(self.args, 'frames_per_clip', None) == 30:
                from f30_inputs import displayed
                row = dict(row, evidence=displayed(row['evidence']))
            return self.encode(row)
        return self.encode_draw(sample_draw(row,self.args,self.bank,random))

    def encode_draw(self, item):
        pos,neg,blind = item.positive,item.negative,item.blind
        encoded = self.encode(pos)
        negative = self.encode(neg) if neg is not None else None
        if self.args.mixture:
            visual_batches = [encoded] if negative is None else [encoded,negative]
            actual = sum(int(b['image_grid_thw'].prod(dim=1).sum()) // 4 for b in visual_batches)
            if actual != item.tokens or actual > self.args.visual_token_budget:
                raise ValueError(f"{pos['uid']}: visual grid has {actual} tokens, planned {item.tokens}")
        if not self.args.mixture or (item.grounded and not self.args.contrastive):
            return encoded
        labels = sorted(pos['options'])
        uid = pos['uid']
        if self.reference is None or uid not in self.reference:
            raise ValueError(f'{uid}: missing canonical TR no-evidence reference vector')
        reference = torch.tensor(self.reference[uid],dtype=torch.float32)
        encoded['tokens'] = torch.tensor(label_ids(self.encoder.processor.tokenizer, labels))
        if blind is not None:
            encoded.update(blind=self.encode(blind), reference=reference)
        if item.grounded:
            encoded.update(negative=negative, target_index=labels.index(pos['answer']))
        else:
            encoded['fallback_reference'] = reference[item.order]
        return encoded


def option_logits(model, batch, tokens):
    shifted = batch['labels'][:,1:]
    matches = torch.isin(shifted,tokens)
    positions = torch.where(matches[0])[0]
    if len(positions) != 1:
        raise ValueError('expected one supervised option-letter position')
    kwargs = {k:v for k,v in batch.items() if k != 'labels'}
    return model(**kwargs, logits_to_keep=positions, use_cache=False).logits[0,0,tokens].float()


def objective(pos, neg, blind, ref_logp, target, args):
    lp = pos.log_softmax(-1)[target]
    difference = lp - neg.log_softmax(-1)[target]
    hinge = (args.margin - difference).clamp_min(0)
    kl = F.kl_div(blind.log_softmax(-1),ref_logp,log_target=True,reduction='sum')
    return -lp + args.hinge_weight*hinge + args.kl_weight*kl


def positive_batch(inputs):
    metadata = ('negative','blind','tokens','reference','target_index','fallback_reference')
    return {k:v for k,v in inputs.items() if k not in metadata}


def fallback_terms(model, inputs, args, forward):
    def kl(batch, reference):
        logits = forward(model,batch,inputs['tokens'])
        return F.kl_div(logits.log_softmax(-1),reference,log_target=True,reduction='sum')

    yield args.w_fallback * kl(positive_batch(inputs), inputs['fallback_reference'])
    if args.contrastive:
        yield args.kl_weight * kl(inputs['blind'], inputs['reference'])


def split_loss_backward(model, inputs, args, backward, accumulation):
    if 'fallback_reference' in inputs:
        value = 0.
        for term in fallback_terms(model,inputs,args,option_logits):
            backward(term/accumulation)
            value = value + term.detach()/accumulation
        return value
    pos,neg,blind = positive_batch(inputs),inputs['negative'],inputs['blind']
    tokens,target = inputs['tokens'],inputs['target_index']
    # A no-grad negative gives both partner values for the active-set decision.
    # Hold that decision fixed for both backwards. A fresh dropout mask in the
    # negative replay is the only approximation, and no optimizer step intervenes.
    with torch.no_grad():
        partner = option_logits(model,neg,tokens).log_softmax(-1)[target]
    lp = option_logits(model,pos,tokens).log_softmax(-1)[target]
    gap = args.margin - lp.detach() + partner
    active = (gap>0).to(lp.dtype)
    value = -lp.detach() + args.hinge_weight*gap.clamp_min(0)
    backward(-(1+args.hinge_weight*active)*lp/accumulation)
    if active.item():
        ln = option_logits(model,neg,tokens).log_softmax(-1)[target]
        backward(args.hinge_weight*ln/accumulation)
    blind_lp = option_logits(model,blind,tokens).log_softmax(-1)
    kl = F.kl_div(blind_lp,inputs['reference'],log_target=True,reduction='sum')
    backward(args.kl_weight*kl/accumulation)
    return (value+args.kl_weight*kl.detach())/accumulation


class EvidenceTrainer(AnswerOnlyTrainer):
    def _get_train_sampler(self, train_dataset=None):
        if self.smoke:
            return torch.utils.data.SequentialSampler(train_dataset)
        return super()._get_train_sampler(train_dataset)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if 'draw_uid' in inputs:
            key = (inputs.get('draw_epoch',int(self.state.epoch or 0)),inputs['draw_uid'])
            inputs = self.encoder.encode_draw(self.draws[key])

        if not self.split_backward or 'blind' not in inputs:
            return super().training_step(model,inputs,num_items_in_batch)
        # One GPU, BF16, AdamW. Trainer owns clipping, optimizer, scheduler,
        # and the accumulation window, including its short final window.
        model.train()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            return split_loss_backward(model,inputs,self.recipe,self.accelerator.backward,
                                       self.current_gradient_accumulation_steps)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if 'tokens' not in inputs:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        from torch.utils.checkpoint import checkpoint
        # Checkpoint each whole pass. Backward replays one branch at a time
        # with its own RNG state, giving both sides of the hinge exact gradients.
        def forward(model,batch,tokens):
            return checkpoint(option_logits,model,batch,tokens,use_reentrant=False)
        if 'fallback_reference' in inputs:
            loss = sum(fallback_terms(model,inputs,self.recipe,forward if self.recipe.contrastive else option_logits))
        else:
            logits = [forward(model,batch,inputs['tokens'])
                      for batch in (positive_batch(inputs),inputs['negative'],inputs['blind'])]
            loss = objective(*logits, inputs['reference'],inputs['target_index'],self.recipe)
        return (loss, {'loss':loss}) if return_outputs else loss


def load_reference(rows, required_uids):
    from journal import predictions
    from study import catalog, config, digest
    if not required_uids:
        return {}
    try:
        folder = reference_folder()
    except FileNotFoundError as exc:
        raise ValueError(f'Missing TR no-evidence reference job for {len(required_uids)} required UIDs '
                         f'(including {min(required_uids)}). Complete the TR reference job before training.') from exc
    cfg = read(folder/'run_config.json')
    if (read(folder/'status.json')['state'] != 'complete' or cfg['variant'] not in ('reference','scores')
            or cfg['adapter'] != config('reference','TR')['adapter']
            or cfg['input_sha256'] != catalog()['TR']['input_sha256']
            or cfg['adapter_sha256'] != digest(Path(cfg['adapter'])/'adapter_model.safetensors')):
        raise ValueError(f'{folder}: expected completed TR references from the frozen original adapter')
    cache = predictions(folder/'predictions.jsonl')
    missing = required_uids - cache.keys()
    if missing:
        raise ValueError(f"Missing TR no-evidence reference vectors for {len(missing)} UID(s): "
                         + ', '.join(sorted(missing)))
    result = {}
    for row in rows:
        uid = row['uid']
        if uid not in required_uids:
            continue
        entry = cache[uid]
        cells = entry.get('shifts')
        if not cells or not isinstance(cells[0].get('NE'),list):
            raise ValueError(f'{uid}: missing canonical TR no-evidence reference vector')
        cell = cells[0]
        n = len(row['options'])
        lp = torch.tensor(cell['NE'], dtype=torch.float32)
        if (entry.get('video_id') != row['video_id'] or cell.get('order') != list(range(n))
                or lp.shape != (n,) or not lp.isfinite().all() or lp.logsumexp(0).abs() >= 1e-4):
            raise ValueError(f'{uid}: invalid canonical TR no-evidence reference vector')
        result[uid] = cell['NE']
    return result


class SmokeTiming(TrainerCallback):
    def __init__(self, mock):
        self.mock = mock
        self.seconds = []
        self.updates = []
        self.window = 0

    def clock(self):
        if not self.mock:
            torch.cuda.synchronize()
        return time.perf_counter()

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = self.clock()

    def on_substep_end(self, args, state, control, **kwargs):
        end = self.clock()
        self.seconds.append(end-self.start)
        self.start = end

    def on_step_end(self, args, state, control, **kwargs):
        self.on_substep_end(args, state, control, **kwargs)
        self.updates.append(sum(self.seconds[self.window:]))
        self.window = len(self.seconds)


def mock_backend(a):
    from transformers import AutoProcessor

    class Tiny(torch.nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.head = torch.nn.Linear(2,vocab)

        def forward(self,input_ids,logits_to_keep,attention_mask,**kwargs):
            state = input_ids[:,logits_to_keep].float()/100000
            signal = kwargs.get('pixel_values',torch.zeros(1)).float().mean()
            return SimpleNamespace(logits=self.head(torch.stack((state,state*0+signal),-1)))

    processor = AutoProcessor.from_pretrained(a.model,local_files_only=True)
    processor.tokenizer.padding_side = 'right'
    return Tiny(len(processor.tokenizer)),processor,FrameAnswerCollator(processor,a.max_length)


def training_backend(a):
    from peft import LoraConfig, get_peft_model
    model,processor,encoder,targets = load_training_backend(a)
    if targets != ORIGINAL['lora_target_modules']:
        raise ValueError('base LM LoRA targets differ from reference')
    model.config.use_cache = model.config.text_config.use_cache = False
    model = get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.lora_rank,
                           lora_alpha=a.lora_alpha,lora_dropout=a.lora_dropout,target_modules=targets))
    return model,processor,encoder


def training_arguments(a, out, smoke=False, mock=False):
    from transformers import TrainingArguments
    return TrainingArguments(output_dir=str(out),num_train_epochs=1 if smoke else a.epochs,max_steps=a.max_steps,
            per_device_train_batch_size=a.batch_size,per_device_eval_batch_size=a.batch_size,
            gradient_accumulation_steps=a.gradient_accumulation_steps,learning_rate=a.learning_rate,
            optim='adamw_torch',lr_scheduler_type=a.lr_scheduler,warmup_ratio=a.warmup_ratio,
            weight_decay=a.weight_decay,use_cpu=mock,bf16=not mock,gradient_checkpointing=not mock,
            gradient_checkpointing_kwargs={'use_reentrant':False},eval_strategy='no' if smoke else 'epoch',
            save_strategy='no' if smoke else 'epoch',
            save_total_limit=2,load_best_model_at_end=not smoke,metric_for_best_model='eval_loss',greater_is_better=False,
            logging_steps=a.logging_steps,report_to='none',run_name=a.name,seed=a.seed,data_seed=a.seed,
            remove_unused_columns=False,label_names=['labels'],prediction_loss_only=True)


def build_trainer(a,out,training,valid,bank,ref,draws,split_backward,timing,mock):
    smoke = timing is not None
    model,processor,encoder = mock_backend(a) if mock else training_backend(a)
    out.mkdir(parents=True,exist_ok=True)
    args = training_arguments(a,out,smoke,mock)
    collator = DrawCollator(a,encoder,bank,ref)
    # Trainer prefetches the whole accumulation window. Stage only draw keys and
    # materialize each visual microbatch when its forward/backward actually starts.
    def collate(batch):
        return batch[0] if 'draw_uid' in batch[0] else collator(batch)

    trainer = EvidenceTrainer(model=model,args=args,train_dataset=training,eval_dataset=valid,
                data_collator=collate,processing_class=processor,callbacks=[timing] if smoke else [])
    trainer.recipe = a
    trainer.encoder = collator
    trainer.draws = draws
    trainer.smoke = smoke
    trainer.split_backward = split_backward
    return trainer


def run_training(name, split_backward=False, smoke_steps=None, mock=False):
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from study import cpu_only
    smoke = smoke_steps is not None
    if mock:
        cpu_only()
        if not smoke:
            raise ValueError('the CPU mock is for smoke only')
    elif not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('one admitted BF16 GPU required')
    a = recipe(name)
    set_seed(a.seed)
    rows, valid = dataset('TR'), dataset('D3')
    check_disjoint(rows,valid)
    bank = EvidenceBank() if a.mixture else None
    f30 = getattr(a, 'frames_per_clip', None) == 30
    draws = two_epoch_draws(rows,a,bank) if a.mixture or f30 or smoke else {}
    training = [dict(draw_uid=row['uid']) for row in rows] if draws else rows
    if smoke:
        if f30:
            from f30_census import smoke_keys
            selected = smoke_keys(name, draws, smoke_steps)
        else:
            selected = largest_draws(draws,smoke_steps)
        training = [dict(draw_uid=uid,draw_epoch=epoch) for epoch,uid in selected]
    ref = None
    if a.mixture:
        required_uids = {uid for (_, uid), item in draws.items() if a.contrastive or not item.grounded}
        ref = ({r['uid']:[-math.log(len(r['options']))]*len(r['options']) for r in rows}
               if mock else load_reference(rows,required_uids))
    if smoke and not mock:
        torch.cuda.reset_peak_memory_stats()
    out = (HERE/'.runtime'/'train_smoke' if smoke else HERE/'checkpoints')/name
    timing = SmokeTiming(mock) if smoke else None
    if smoke:
        result_path = HERE/'verification'/f"train_smoke_{name}{'_mock' if mock else ''}.json"
        completed = False
        trainer = None
        try:
            trainer = build_trainer(a,out,training,valid,bank,ref,draws,split_backward,timing,mock)
            trainer.train()
            completed = len(timing.seconds)==smoke_steps
            if not completed:
                raise RuntimeError(f'expected {smoke_steps} microsteps, observed {len(timing.seconds)}')
        finally:
            save(result_path,dict(config=name,device='cpu-mock' if mock else torch.cuda.get_device_name(),
                 complete=completed,requested_microsteps=smoke_steps,completed_microsteps=len(timing.seconds),
                 optimizer_updates=trainer.state.global_step if trainer is not None else 0,accumulation=a.gradient_accumulation_steps,
                 visual_token_budget=getattr(a,'visual_token_budget',None),peak_reserved_gib=None if mock else torch.cuda.max_memory_reserved()/2**30,
                 peak_allocated_gib=None if mock else torch.cuda.max_memory_allocated()/2**30,
                 draw_statistics=draw_statistics({k:draws[k] for k in selected},a),
                 seconds_per_optimizer_update=timing.updates,seconds_per_microstep=timing.seconds,draws=[dict(epoch=e+1,uid=u,visual_tokens=draws[e,u].tokens)
                                                            for e,u in selected]))
        return

    trainer = build_trainer(a,out,training,valid,bank,ref,draws,split_backward,timing,mock)
    saved = dict(vars(a), split_backward=split_backward, world_size=1,
                 lora_target_modules=ORIGINAL['lora_target_modules'],enable_thinking=False,
                 prompt_version=2, output_format='answer-only', optimizer='adamw_torch')
    if draws:
        save(out/'draw_statistics.json',draw_statistics(draws,a))
    save(out/'training_config.json',saved)
    checkpoint = get_last_checkpoint(str(out))
    result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = dict(train=result.metrics,validation=trainer.evaluate(),
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    trainer.save_model(str(out/'adapter'))
    trainer.processing_class.save_pretrained(out/'adapter')
    save(out/'adapter/training_config.json',saved)
    save(out/'metrics.json',metrics)
    trainer.save_state()


if __name__ == '__main__':
    import argparse
    import os
    from study import ADAPTERS, TEMPLATE
    f30_names = tuple(name + '-F30' for name in ADAPTERS)
    parser = argparse.ArgumentParser(description='Plan or launch a one-GPU SFT recipe through empty-device admission')
    parser.add_argument('config', choices=(*ADAPTERS,*f30_names))
    parser.add_argument('--smoke-steps',type=int,metavar='N',help='run N training microsteps')
    parser.add_argument('--worst-case',action='store_true',help='use the largest accepted two-epoch draws')
    parser.add_argument('--mock',action='store_true',help='exercise smoke locally with the CPU test model')
    parser.add_argument('--launch', action='store_true')
    cli = parser.parse_args()
    if cli.worst_case != (cli.smoke_steps is not None):
        parser.error('use --smoke-steps N and --worst-case together')
    if cli.worst_case and (cli.config not in ('B2','B3',*f30_names) or cli.smoke_steps < 1):
        parser.error('worst-case smoke requires F30 or B2/B3 and N >= 1')
    if cli.mock:
        if not cli.worst_case or cli.launch:
            parser.error('--mock requires worst-case smoke on CPU')
        run_training(cli.config,smoke_steps=cli.smoke_steps,mock=True)
        raise SystemExit(0)
    queue_python = TEMPLATE['worker_python']
    queue_script = 'run_queue.py' if cli.config in ADAPTERS else 'stage_b_queue.py'
    argv = [queue_python, '-B', str(HERE/queue_script), 'train', cli.config, '--max-gpus', '1']
    if cli.worst_case:
        argv += ['--smoke-steps',str(cli.smoke_steps)]
    if cli.launch:
        argv.append('--launch')
    os.execv(queue_python, argv)
