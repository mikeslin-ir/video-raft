"""Count the seeded training passes and verify each maximum with full processor tensors on CPU."""
from collections import defaultdict
from statistics import mean
import math
import sys

from study import HERE, cpu_only, dataset, digest, read, save
from f30_inputs import F30_NAMES, displayed
from train_evidence import (EvidenceBank, FrameAnswerCollator, draw_statistics, frame_tokens,
                            recipe, records, two_epoch_draws)


def signature(name):
    files = ['configs/'+name+'.json', 'train_evidence.py', 'frame_inputs.py',
             'frame_density/study.json', 'inputs/train_negatives.json', 'inputs/train_clips.jsonl']
    # Length is the output of the census. Exclude it from the input fingerprint.
    from hashlib import sha256
    import json
    settings = vars(recipe(name)).copy()
    settings.pop('max_length')
    return dict(recipe=sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
                **{f:digest(HERE/f) for f in files[1:]},
                **{d:digest(read(HERE/'inputs/catalog.json')[d]['data']) for d in ('TR','TG','D3')})


def smoke_keys(name, draws, steps):
    report = read(HERE/'verification'/f'census-{name}.json')
    if report['signature'] != signature(name):
        raise ValueError('F30 inputs changed. Re-run the CPU census.')
    if not 1 <= steps <= len(draws):
        raise ValueError(f'expected 1 through {len(draws)} smoke microsteps')
    return [tuple(k) for k in report['longest_first'][:steps]]


def length(p, record):
    messages = record['messages'] + [dict(role='assistant',content=record['target'])]
    text = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    ids = p.tokenizer(text, add_special_tokens=False).input_ids
    # The collator ends at the supervised assistant EOS (before the template newline).
    size = len(ids) - ids[::-1].index(p.tokenizer.eos_token_id)
    images = [b for b in record['messages'][1]['content'] if b['type']=='image']
    if ids.count(p.image_token_id) != len(images):
        raise ValueError('image placeholder count differs from displayed JPEG count')
    return size + sum(frame_tokens(b['image'], b['max_pixels'])-1 for b in images)


def census(name):
    from transformers import AutoProcessor
    a = recipe(name)
    p = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    p.tokenizer.padding_side = 'right'
    encoder = FrameAnswerCollator(p, 262144)
    draws = two_epoch_draws(dataset('TR'), a, EvidenceBank() if a.mixture else None)
    populations = defaultdict(list)
    maxima, ranks = {}, {}
    def count(role, row):
        n = length(p, records(row,a))
        populations[role].append(n)
        if role not in maxima or n > maxima[role][0]:
            maxima[role] = (n,row)
        return n

    for key, draw in draws.items():
        sizes = [count(role,row) for role,row in (('positive',draw.positive),('negative',draw.negative),
                                                   ('blind',draw.blind)) if row is not None]
        ranks[key] = (max(sizes),sum(sizes))
    for row in dataset('D3'):
        count('validation',dict(row,evidence=displayed(row['evidence'])))
    checks = {}
    for role,(n,row) in maxima.items():
        batch = encoder([records(row,a)])
        actual = batch['input_ids'].shape[-1]
        images = sum(len(c['frame_paths']) for c in row['evidence'])
        if actual != n or (images and len(batch['image_grid_thw']) != images):
            raise ValueError(f'{role}/{row["uid"]}: {actual} vs {n} planned tokens or JPEG mismatch')
        checks[role] = dict(uid=row['uid'],tokens=actual,images=images,clips=len(row['evidence']))
        del batch
    summary = {r:dict(n=len(v),mean=mean(v),max=max(v)) for r,v in populations.items()}
    training = [v for r,values in populations.items() if r != 'validation' for v in values]
    report = dict(config=name,processor=type(p).__name__,signature=signature(name),
                  training=dict(n=len(training), mean=mean(training), max=max(training)),
                  passes=summary,full_processor_maxima=checks,
                  max_length=256*math.ceil(max(v[0] for v in maxima.values())/256),
                  mean_tokens_per_draw=sum(training)/len(draws),
                  draw_statistics=draw_statistics(draws,a),
                  longest_first=sorted(draws,key=ranks.get,reverse=True))
    save(HERE/'verification'/f'census-{name}.json', report)
    print(name,summary,report['max_length'],flush=True)


if __name__ == '__main__':
    cpu_only()
    for name in sys.argv[1:] or F30_NAMES:
        if name not in F30_NAMES:
            raise SystemExit(f'unknown F30 recipe {name}')
        census(name)
