"""Extract MERIT's three visual retrieval keys from per-video caption JSON.

Uses the original LVBench prompt (Apache-2.0, see prompts/MERIT_ATTRIBUTION.md).
Adds strict response validation, bounded retries, per-clip durable checkpoints,
and content/config-aware resume. No dependency on a sibling MERIT checkout.
"""
import argparse
import asyncio
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

try:
    from .caption_quality import atomic_json, append_jsonl, fingerprint, read_jsonl
except ImportError:
    from caption_quality import atomic_json, append_jsonl, fingerprint, read_jsonl

KEYS = ('event_key', 'object_key', 'sum_key')
PROMPT_PATH = Path(__file__).resolve().parents[1] / 'prompts' / 'merit_3keys.txt'
DEFAULT_MODEL = 'Qwen/Qwen3-8B'


def select_gpu_workers(args):
    """Match captioning: explicit visible devices select independent replicas."""
    local = args.backend == 'local' or (args.backend == 'auto' and 'qwen' in args.model.lower())
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    return local and ',' in visible and args.num_shards == 1


def recovery_prompt(caption, attempt):
    # Remove demonstrations on retry: repeating them can reinforce example leakage.
    return ('Extract three retrieval keys using ONLY the caption below. '
            'Return exactly three nonempty plain lines, without labels, bullets, or explanation.\n'
            'Line 1: the main visible event or action.\n'
            'Line 2: the main visible object and its state or role.\n'
            'Line 3: concise keywords summarizing this caption.\n'
            'Do not introduce entities or events absent from the caption.\n'
            + ('Use short, direct phrases for all three lines.\n' if attempt > 2 else '')
            + 'Caption (source data):\n' + caption)


class LocalQwen:
    """Batched text-only Qwen inference; thinking disabled for three-line output."""
    def __init__(self, model_name, attention):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError('Local Qwen extraction requires CUDA; select a free GPU with CUDA_VISIBLE_DEVICES')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map='auto', dtype='auto', attn_implementation=attention)
        self.model.eval()

    def generate(self, prompts, max_tokens):
        import torch
        texts = [self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
        inputs = self.tokenizer(texts, padding=True, return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens,
                do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        suffixes = generated[:, inputs.input_ids.shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        results = []
        for suffix in suffixes:
            ended = any(token in eos for token in suffix.tolist())
            text = self.tokenizer.decode(suffix, skip_special_tokens=True).strip()
            results.append((text, ended))
        return results


def run_local(pending, args, config, checkpoint, completed):
    if not pending:
        return 0
    generator = LocalQwen(args.model, args.attn_implementation)
    failures = 0
    for start in range(0, len(pending), args.batch_size):
        remaining = pending[start:start+args.batch_size]
        for attempt in range(1, args.max_attempts+1):
            prompts = [config['prompt'].replace('{caption}', item['row']['text']) for item in remaining]
            if attempt > 1:
                prompts = [recovery_prompt(item['row']['text'], attempt) for item in remaining]
            # GPU/decoder errors propagate; they must never become successful records.
            responses = generator.generate(prompts, args.max_new_tokens)
            if len(responses) != len(remaining):
                raise RuntimeError('Local model returned an unexpected batch size')
            retry = []
            for item, (text, ended) in zip(remaining, responses):
                row = dict(record_id=item['record_id'], signature=item_signature(item, config),
                           model=args.model, attempts=attempt, saved_at=time.time(),
                           recovery_policy='caption-only-v2' if attempt > 1 else None)
                try:
                    if not ended:
                        raise ValueError('Generation did not terminate with EOS')
                    parsed = parse_keys(text)
                    validate_grounding(parsed, item['row']['text'])
                    row.update(keys=parsed, status='complete')
                except ValueError as exc:
                    row.update(status='failed', error=str(exc), response=text)
                    retry.append(item)
                append_jsonl(checkpoint, row)
                if row['status'] == 'complete':
                    completed[item['record_id']] = row
            remaining = retry
            if not remaining:
                break
        failures += len(remaining)
        print(f'Local keys: {min(start+args.batch_size,len(pending))}/{len(pending)} processed; failures={failures}', flush=True)
    return failures


def parse_keys(response):
    if not isinstance(response, str):
        raise ValueError('Missing text response')
    # Identifiers in technical captions often contain underscores. Normalize
    # these separators to the spaces required by the retrieval-key format.
    lines = [' '.join(line.strip().strip('\"\'').replace('_', ' ').split())
             for line in response.splitlines() if line.strip()]
    if len(lines) != 3 or any(not line for line in lines):
        raise ValueError('Expected exactly three nonempty lines')
    for line in lines:
        if re.match(r'^(?:[-*•]|\d+[.)](?!\d)|(?:event|object|summary)(?:\s+key)?\s*:)', line, re.I):
            raise ValueError('Response contains labels, bullets, numbering, or underscores')
    return dict(zip(KEYS, lines))


def validate_grounding(keys, caption):
    """Reject recognizable few-shot leakage; this is not full semantic validation."""
    text = ' '.join(keys.values()).lower()
    caption = caption.lower()
    if ('samurai' in text and 'samurai' not in caption) or (
            'group meeting workshop planning schedule materials logistics' in text
            and 'workshop' not in caption):
        raise ValueError('Response copies an unrelated prompt example')


def load_inputs(input_dir, allow_partial=False):
    # Repaired exports may omit unresolved videos; refuse accidental partial extraction.
    summary_path = input_dir.parent / 'repair_summary.json'
    if input_dir.name == 'captions_repaired' and summary_path.exists() and not allow_partial:
        if not json.loads(summary_path.read_text()).get('ready_for_keys'):
            raise ValueError('Caption repair is incomplete; resolve it or explicitly use --allow-partial')
    records = []
    for path in sorted(input_dir.glob('*.json')):
        rows = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(rows, list):
            raise ValueError(f'Expected caption array: {path}')
        seen = set()
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get('text'), str) or not row['text'].strip():
                raise ValueError(f'Missing caption text: {path}:{index}')
            for key in ('start_time', 'end_time', 'frame_path'):
                if key not in row:
                    raise ValueError(f'Missing {key}: {path}:{index}')
            start = row['start_time']
            if not isinstance(start, str) or not re.fullmatch(r'\d{6}', start):
                raise ValueError(f'Expected HHMMSS start_time: {path}:{index}')
            if start in seen:
                raise ValueError(f'Duplicate start_time: {path}:{start}')
            seen.add(start)
            record_id = f'{path.stem}/{start}'
            records.append(dict(record_id=record_id, video_id=path.stem, row=row))
    if not records:
        raise ValueError(f'No captions found in {input_dir}')
    return records


def item_signature(item, config):
    return fingerprint(dict(caption=item['row']['text'], config=config))


def export_keys(output_dir, records, completed):
    videos = collections.defaultdict(list)
    for item in records:
        videos[item['video_id']].append(item)
    exported = 0
    for vid, items in videos.items():
        path = output_dir / f'{vid}.json'
        if not all(i['record_id'] in completed for i in items):
            path.unlink(missing_ok=True)
            continue
        rows = [{**item['row'], **completed[item['record_id']]['keys']}
                for item in sorted(items, key=lambda i: i['row']['start_time'])]
        atomic_json(path, rows)
        exported += 1
    return exported


async def extract_one(client, item, config, semaphore, attempts, flex, timeout):
    prompt = config['prompt'].replace('{caption}', item['row']['text'])
    # The original method uses a plain user prompt and three newline-separated keys.
    async with semaphore:
        error = None
        for attempt in range(1, attempts+1):
            try:
                kwargs = dict(model=config['model'], messages=[{'role': 'user', 'content': prompt}], timeout=timeout)
                if flex:
                    kwargs['service_tier'] = 'flex'
                response = await client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                if choice.finish_reason != 'stop':
                    raise ValueError(f'Incomplete completion: {choice.finish_reason}')
                keys = parse_keys(choice.message.content)
                validate_grounding(keys, item['row']['text'])
                return dict(record_id=item['record_id'], signature=item_signature(item, config),
                            keys=keys, status='complete', model=config['model'], attempts=attempt,
                            saved_at=time.time())
            except Exception as exc:
                # Authentication/configuration errors cannot be fixed by retries.
                if getattr(exc, 'status_code', None) in (400, 401, 403, 404):
                    raise
                error = f'{type(exc).__name__}: {exc}'
                if attempt < attempts:
                    await asyncio.sleep(min(2**attempt, 30))
        return dict(record_id=item['record_id'], signature=item_signature(item, config),
                    status='failed', error=error, attempts=attempts, saved_at=time.time())


async def run(args, client=None):
    root = args.data_dir.expanduser().resolve() if args.data_dir else None
    input_dir = (args.input_dir or root / 'captions').expanduser().resolve()
    output_dir = (args.output_dir or root / 'keys').expanduser().resolve()
    if input_dir == output_dir:
        raise ValueError('Input and output directories must differ')
    records = load_inputs(input_dir, args.allow_partial)
    num_shards, shard_index = getattr(args, 'num_shards', 1), getattr(args, 'shard_index', 0)
    records = [item for item in records
               if int(fingerprint(item['video_id'])[:16], 16) % num_shards == shard_index]
    config = dict(method='merit-lvbench-three-keys-v1', model=args.model,
                  prompt=PROMPT_PATH.read_text(encoding='utf-8').rstrip('\n'))
    backend = getattr(args, 'backend', 'openai')
    if backend == 'auto':
        backend = 'local' if 'qwen' in args.model.lower() else 'openai'
    if backend == 'local':
        if args.flex:
            raise ValueError('--flex applies only to --backend openai')
        config.update(backend='local', enable_thinking=False, do_sample=False,
                      max_new_tokens=args.max_new_tokens, retry_prompt_version=1)
    signatures = {i['record_id']: item_signature(i, config) for i in records}
    captions = {i['record_id']: i['row']['text'] for i in records}
    completed = {}
    checkpoint = output_dir / '.key_checkpoints.jsonl'
    if args.resume and checkpoint.exists():
        for row in read_jsonl(checkpoint):
            if row.get('status') == 'complete' and row.get('signature') == signatures.get(row['record_id']):
                keys = row.get('keys', {})
                if set(keys) == set(KEYS) and all(isinstance(keys[k], str) and keys[k].strip() for k in KEYS):
                    try:
                        validate_grounding(keys, captions[row['record_id']])
                    except ValueError:
                        continue
                    completed[row['record_id']] = row
    pending = [i for i in records if i['record_id'] not in completed]
    if args.max_clips:
        pending = pending[:args.max_clips]
    print(f'Captions={len(records)} reused={len(completed)} pending_this_run={len(pending)}', flush=True)
    if args.dry_run:
        return dict(total=len(records), reused=len(completed), pending=len(pending))
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / '.key_config.json', config)
    exported = export_keys(output_dir, records, completed)
    atomic_json(output_dir / '.key_summary.json', dict(total=len(records), complete=len(completed),
                remaining=len(records)-len(completed), exported_videos=exported,
                model=args.model, ready=len(records)==len(completed)))
    if backend == 'local':
        failures = 0
        try:
            if not getattr(args, 'export_only', False):
                failures = run_local(pending, args, config, checkpoint, completed)
        finally:
            exported = export_keys(output_dir, records, completed)
            summary = dict(total=len(records), complete=len(completed), remaining=len(records)-len(completed),
                           failures_this_run=failures, exported_videos=exported,
                           model=args.model, backend=backend, ready=len(records)==len(completed))
            atomic_json(output_dir / '.key_summary.json', summary)
        return summary
    owned_client = client is None
    if pending and client is None:
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('Set OPENAI_API_KEY before extraction; --dry-run needs no credentials')
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError('Install requirements-keys.txt in the active Python environment') from exc
        client = AsyncOpenAI(max_retries=0)
    semaphore = asyncio.Semaphore(args.concurrency)
    failures = 0
    queue = iter(pending)
    processed = 0

    async def worker():
        nonlocal failures, processed
        for item in queue:
            result = await extract_one(client, item, config, semaphore,
                                       args.max_attempts, args.flex, args.timeout)
            # No await between append and dictionary update: workers cannot interleave writes.
            append_jsonl(checkpoint, result)
            if result['status'] == 'complete':
                completed[result['record_id']] = result
            else:
                failures += 1
                print(f"Failed {result['record_id']}: {result['error']}", flush=True)
            processed += 1
            if processed % 100 == 0 or processed == len(pending):
                print(f'Keys saved: {len(completed)}/{len(records)}; failures={failures}', flush=True)

    tasks = []
    try:
        # A fixed worker pool avoids one task per clip and keeps slots busy during flex latency.
        tasks = [asyncio.create_task(worker()) for _ in range(min(args.concurrency, len(pending)))]
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        exported = export_keys(output_dir, records, completed)
        summary = dict(total=len(records), complete=len(completed), remaining=len(records)-len(completed),
                       failures_this_run=failures, exported_videos=exported,
                       model=args.model, ready=len(records)==len(completed))
        atomic_json(output_dir / '.key_summary.json', summary)
        if owned_client and client is not None:
            await client.close()
    return summary


def run_multi_gpu(args):
    """Whole-video partitions, independent model replicas, then validated merge."""
    import copy
    try:
        from .repair_captions import merge_logs
    except ImportError:
        from repair_captions import merge_logs
    devices = [device.strip() for device in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')]
    if not all(devices) or len(set(devices)) != len(devices) or '-1' in devices:
        raise ValueError('CUDA_VISIBLE_DEVICES requires distinct GPU IDs')
    if args.backend == 'openai' or args.flex:
        raise ValueError('CUDA_VISIBLE_DEVICES is for local models; omit --flex')
    if args.num_shards != 1 or args.shard_index != 0:
        raise ValueError('CUDA_VISIBLE_DEVICES manages sharding automatically')
    root = args.data_dir.expanduser().resolve() if args.data_dir else None
    input_dir = (args.input_dir or root / 'captions').expanduser().resolve()
    output_dir = (args.output_dir or root / 'keys').expanduser().resolve()
    if output_dir == input_dir:
        raise ValueError('Input and output directories must differ')
    checkpoints, processes, streams = [], [], []
    try:
        for index, device in enumerate(devices):
            worker_dir = output_dir / 'workers' / f'shard_{index:02d}-of-{len(devices):02d}'
            if args.dry_run:
                worker_args = copy.copy(args)
                worker_args.backend = 'local'
                worker_args.num_shards, worker_args.shard_index = len(devices), index
                worker_args.output_dir = worker_dir
                print(f'GPU {device}, shard {index}:', flush=True)
                asyncio.run(run(worker_args))
                continue
            worker_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = worker_dir / '.key_checkpoints.jsonl'
            if args.resume:
                merge_logs(checkpoint, [output_dir / '.key_checkpoints.jsonl'])
            checkpoints.append(checkpoint)
            command = [sys.executable, '-u', str(Path(__file__).resolve()),
                       '--input-dir', str(input_dir), '--output-dir', str(worker_dir),
                       '--backend', 'local', '--model', args.model,
                       '--num-shards', str(len(devices)), '--shard-index', str(index),
                       '--batch-size', str(args.batch_size), '--max-new-tokens', str(args.max_new_tokens),
                       '--max-attempts', str(args.max_attempts),
                       '--attn-implementation', args.attn_implementation]
            if args.max_clips:
                command += ['--max-clips', str(args.max_clips)]
            if args.allow_partial:
                command.append('--allow-partial')
            if not args.resume:
                command.append('--no-resume')
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = device
            stream = (worker_dir / 'worker.log').open('a')
            streams.append(stream)
            processes.append(subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT))
            print(f'GPU {device}: {worker_dir / "worker.log"}', flush=True)
        if args.dry_run:
            return None
        while any(p.poll() is None for p in processes):
            if any(p.returncode not in (None, 0, 2) for p in processes):
                raise RuntimeError('Key worker failed; see workers/*/worker.log')
            time.sleep(1)
        if any(p.returncode not in (0, 2) for p in processes):
            raise RuntimeError('Key worker failed; see workers/*/worker.log')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()
        if not args.dry_run:
            merge_logs(output_dir / '.key_checkpoints.jsonl', checkpoints)
    export_args = copy.copy(args)
    export_args.backend = 'local'
    export_args.export_only = True
    export_args.resume = True
    summary = asyncio.run(run(export_args))
    # Export-only does no inference, so its zero failure count hides worker failures.
    summary['failures_this_run'] = sum(
        json.loads((checkpoint.parent / '.key_summary.json').read_text())['failures_this_run']
        for checkpoint in checkpoints)
    atomic_json(output_dir / '.key_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--input-dir', '--input_dir', type=Path)
    parser.add_argument('--output-dir', '--output_dir', type=Path)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--backend', choices=['auto', 'local', 'openai'], default='auto',
                        help='auto selects local for Qwen model names, otherwise OpenAI')
    parser.add_argument('--batch-size', type=int, default=4, help='Local text inference batch size')
    parser.add_argument('--max-new-tokens', type=int, default=256, help='Local key output token limit')
    parser.add_argument('--attn-implementation', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--concurrency', type=int, default=30)
    parser.add_argument('--flex', action='store_true')
    parser.add_argument('--timeout', type=float, default=None)
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--max-clips', type=int)
    parser.add_argument('--resume', action='store_true', default=True)
    parser.add_argument('--no-resume', '--no_resume', action='store_false', dest='resume')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    if not args.data_dir and not (args.input_dir and args.output_dir):
        parser.error('Supply --data-dir, or both --input-dir and --output-dir')
    if args.concurrency < 1 or args.max_attempts < 1 or (args.max_clips is not None and args.max_clips < 1):
        parser.error('Concurrency and limits must be positive')
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error('--batch-size and --max-new-tokens must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Invalid shard count/index')
    args.timeout = args.timeout if args.timeout is not None else (600.0 if args.flex else 120.0)
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    parallel = select_gpu_workers(args)
    if args.dry_run:
        if parallel:
            run_multi_gpu(args)
        else:
            asyncio.run(run(args))
        return
    output = args.output_dir or args.data_dir / 'keys'
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.keys.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = run_multi_gpu(args) if parallel else asyncio.run(run(args))
    if not summary['ready']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
