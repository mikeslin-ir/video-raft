"""D4-CG clip permutations and the retrieval-order reference contract."""
import hashlib
import random
from pathlib import Path

from study import HERE, ROOT, SOURCE, config, digest, read

MODELS = ('original', 'B1')
CONDITIONS = ('G1', 'GL', 'REV', 'SH1', 'SH2')
DATA = 'D4-CG'


def variant(model, condition):
    return f'order-{model}-{condition}'


def baseline(model, dataset=DATA):
    root, name = (SOURCE, 'V0') if model == 'original' else (HERE, model)
    return root/'runs'/name/dataset


def permutation(row, condition):
    # D4-CG is a single retrieval round. Use the renderer's actual slot order.
    evidence = sorted(row['evidence'], key=lambda e: (e['round'], e['round_rank']))
    ids = [e['clip_id'] for e in evidence]
    indices = list(range(len(ids)))
    gold = set(row['gold_evidence_ids'])
    seed = None
    if condition in ('G1', 'GL'):
        indices.sort(key=lambda i: ids[i] in gold, reverse=condition == 'G1')
    elif condition == 'REV':
        indices.reverse()
    elif condition in ('SH1', 'SH2'):
        seed = hashlib.sha256(f"{condition}:{row['uid']}".encode()).hexdigest()
        random.Random(int(seed, 16)).shuffle(indices)
    elif condition != 'O0':
        raise ValueError(f'Unknown clip order {condition}')
    ordered = [evidence[i] for i in indices]
    positions = [j for j, e in enumerate(ordered, 1) if e['clip_id'] in gold]
    record = dict(evidence_order=[ids[i] for i in indices], gold_positions=positions,
                  first_gold_position=next(iter(positions), None), shuffle_seed_hex=seed)
    # Only the renderer's internal sort key needs to follow the new slots.
    # Keep clip_id, evidence_id, original retrieval_rank and media on each copy.
    if indices != list(range(len(ids))):
        ordered = [dict(e, round=slot['round'], round_rank=slot['round_rank'])
                   for e, slot in zip(ordered, evidence)]
    return dict(row, evidence=ordered), record


# Compare every configuration field except recorded bookkeeping, resource
# admission and the order-specific provenance below. An unknown field fails closed.
METADATA = {'variant', 'role', 'code_sha256', 'adapter_sha256', 'admission',
            'gpu_uuid', 'cuda_visible_devices', 'gpu_memory_utilization', 'runtime',
            'clip_order', 'o0_config_sha256', 'o0_predictions_sha256'}


def settings(c):
    values = {k: v for k, v in c.items() if k not in METADATA}
    values.setdefault('no_evidence', False)  # archived V0 default
    return values


def runtime_settings(runtime):
    return {k: v for k, v in runtime.items() if k != 'cuda_visible_devices'}


def order_config(model, condition):
    if model not in MODELS or condition not in CONDITIONS:
        raise ValueError((model, condition))
    c = config(model, DATA)
    ref = baseline(model)
    archived = read(ref/'run_config.json')
    if read(ref/'status.json')['state'] != 'complete' or settings(c) != settings(archived):
        raise ValueError(f'{ref}: incomplete or different O0 inference settings')
    expected = (read(SOURCE/'verification/vllm-adapter.json')['sha256'] if model == 'original'
                else {'adapter_model.safetensors': archived['adapter_sha256']})
    adapter = Path(c['adapter'])
    for name, sha in expected.items():
        if digest(adapter/name) != sha:
            raise ValueError(f'{adapter/name}: differs from O0')
    files = ['worker.py', 'study.py', 'journal.py', 'gpu_policy.py', 'attempt.py', 'options.py',
             'clip_order.py', 'order_worker.py']
    code = {name: digest(HERE/name) for name in files}
    for name in ('frame_inference', 'frame_vllm_inference', 'prompting'):
        path = ROOT/'utils'/f'{name}.py'
        code[str(path)] = digest(path)
    if model == 'B1' and any(code[k] != v for k, v in archived['code_sha256'].items()):
        raise ValueError('B1 O0 worker code changed')
    return dict(c, variant=variant(model, condition), clip_order=condition,
                adapter_sha256=expected['adapter_model.safetensors'], code_sha256=code,
                o0_config_sha256=digest(ref/'run_config.json'),
                o0_predictions_sha256=digest(ref/'predictions.jsonl'))
