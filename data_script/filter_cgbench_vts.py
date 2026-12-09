#!/usr/bin/env python3
"""Annotation-based CG-Bench filtering; see FILTER_CGBENCH_VTS.md.

Uses saved 1 fps JPEGs, not retrieval results or captions. Uniform capping and
half-open intervals are explicit implementation choices, not claimed VTS code.
Heavy inference dependencies are loaded only after a cache miss.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSION = 2
STAGES = ('no_evidence', 'supporting', 'outside')


def format_duration(seconds):
    if seconds is None:
        return 'unknown'
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:d}h{minutes:02d}m{seconds:02d}s' if hours else f'{minutes:d}m{seconds:02d}s'


class ProgressReporter:
    """Log-friendly progress plus a live JSON snapshot; independent of inference."""
    def __init__(self, out, total, shard):
        self.out, self.total, self.shard = out, total, shard
        self.started = time.monotonic()
        self.completed = 0
        self.active = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def report(self, *, completed=None, active=None, status='running'):
        with self.lock:
            if completed is not None:
                self.completed = completed
            self.active = active
            elapsed = time.monotonic() - self.started
            remaining = elapsed / self.completed * (self.total - self.completed) if self.completed else None
            snapshot = dict(status=status, shard_index=self.shard, completed_questions=self.completed,
                            total_questions=self.total, elapsed_seconds=elapsed,
                            estimated_remaining_seconds=remaining, active=active,
                            updated_unix=time.time())
            atomic_json(self.out / 'progress.json', snapshot)
            width = 20
            filled = width * self.completed // self.total
            bar = '#' * filled + '-' * (width - filled)
            detail = ''
            if active:
                detail = (f" uid={active['uid']} stage={active['stage']} frames={active['frames']}"
                          f" stage_elapsed={format_duration(time.time() - active['started_unix'])}")
            print(f'[shard {self.shard}] [{bar}] {self.completed}/{self.total} '
                  f'elapsed={format_duration(elapsed)} ETA~{format_duration(remaining)}{detail}', flush=True)

    def _heartbeat(self):
        while not self.stop.wait(30):
            # The main thread is paused in predict/model loading while this runs.
            self.report(active=self.active)

    def start_stage(self, uid, stage, frames):
        active = dict(uid=uid, stage=stage, frames=frames, started_unix=time.time())
        self.report(active=active)
        self.stop.clear()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def end_stage(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_questions(annotations, split_file):
    """Use native labels/times and only import split assignments from old output."""
    assignments, video_splits = {}, {}
    for row in read_jsonl(split_file):
        uid, video, split = str(row['uid']), str(row['video_id']), row['split']
        if uid in assignments or not isinstance(split, str) or not split:
            raise ValueError(f'Duplicate UID or invalid split in split file: {uid}')
        if video in video_splits and video_splits[video] != split:
            raise ValueError(f'Source video occurs in multiple splits: {video}')
        assignments[uid] = (video, split)
        video_splits[video] = split
    rows, seen = [], set()
    for raw in json.loads(Path(annotations).read_text()):
        uid, video = str(raw['qid']), str(raw['video_uid'])
        if uid in seen:
            raise ValueError(f'Duplicate native question: {uid}')
        seen.add(uid)
        if uid not in assignments:
            raise ValueError(f'No existing split for UID {uid}; supply a complete --split-file')
        if assignments[uid][0] != video:
            raise ValueError(f'Video mismatch for UID {uid}')
        choices = raw['choices']
        if not 2 <= len(choices) <= 26 or any(not isinstance(x, str) or not x.strip() for x in choices):
            raise ValueError(f'Invalid choices: {uid}')
        options = {chr(65 + i): value for i, value in enumerate(choices)}
        if raw['right_answer'] not in options:
            raise ValueError(f'Invalid label: {uid}')
        rows.append(dict(uid=uid, video_id=video, split=assignments[uid][1],
                         question=raw['question'], options=options, answer=raw['right_answer'],
                         duration=raw.get('duration'), clue_intervals=raw.get('clue_intervals'),
                         question_type=[raw['sub_category']] if raw.get('sub_category') else []))
    if set(assignments) != seen:
        raise ValueError('Split file contains IDs absent from native annotations')
    return rows


def rule_check(row):
    """Merge touching/overlapping annotations, but never bridge disjoint clues."""
    duration, intervals = row.get('duration'), row.get('clue_intervals')
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        return 'invalid_duration', []
    if not isinstance(intervals, list) or not intervals:
        return 'missing_clue', []
    for pair in intervals:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(t, (int, float)) or not math.isfinite(t) for t in pair)
                or not 0 <= pair[0] < pair[1] <= duration):
            return 'invalid_clue', []
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    if len(merged) != 1:
        return 'multiple_disjoint_intervals', merged
    if merged[0][1] - merged[0][0] > .3 * duration:
        return 'clue_over_30_percent', merged
    return None, merged


def uniform_sample(frames, cap):
    """Endpoint-inclusive integer linspace over eligible ranks; no duplicates/padding."""
    if cap < 1:
        raise ValueError('Frame cap must be positive')
    if len(frames) <= cap:
        return list(frames)
    if cap == 1:
        return [frames[len(frames) // 2]]
    return [frames[i * (len(frames) - 1) // (cap - 1)] for i in range(cap)]


def partition_frames(frames, intervals, duration, interval_convention='half-open'):
    if interval_convention not in ('half-open', 'closed'):
        raise ValueError('Unknown interval convention')
    inside, outside = [], []
    for frame in frames:
        t = frame['timestamp']
        if 0 <= t < duration:
            matches = any(start <= t and (t < end if interval_convention == 'half-open' else t <= end)
                          for start, end in intervals)
            (inside if matches else outside).append(frame)
    return inside, outside


class FrameIndex:
    """Index clips cheaply; materialize JPEG timestamps for one video at a time."""
    def __init__(self, manifest):
        self.clips = defaultdict(list)
        fields = ('clip_id', 'start_time', 'end_time', 'frame_path', 'frame_files',
                  'frame_timestamps', 'sampling_fps', 'frame_count', 'source_duration', 'source_video')
        for row in read_jsonl(manifest):
            self.clips[str(row['video_id'])].append({k: row[k] for k in fields if k in row})
        self.last_video, self.last_frames = None, None
        self.duration_cache = {}

    def probe_duration(self, video):
        """Only probe mismatches; an audio-only tail is not missing visual evidence."""
        if video in self.duration_cache:
            return self.duration_cache[video]
        sources = {c.get('source_video') for c in self.clips[video]}
        if len(sources) != 1 or None in sources:
            raise ValueError(f'Cannot verify source track durations: {video}')
        source = Path(next(iter(sources)))
        probe = json.loads(subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=start_time,duration:format=start_time,duration', '-of', 'json', str(source)
        ], check=True, capture_output=True, text=True, timeout=30).stdout)
        stream = probe['streams'][0]
        container = float(probe['format']['duration'])
        visual_end = (float(stream['duration']) + float(stream.get('start_time', 0))
                      - float(probe['format'].get('start_time', 0)))
        if not all(math.isfinite(x) and x > 0 for x in (container, visual_end)):
            raise ValueError(f'Invalid source track durations: {video}')
        result = dict(container_duration=container, visual_end=visual_end)
        self.duration_cache[video] = result
        return result

    def frames(self, video):
        if video == self.last_video:
            return self.last_frames
        if video not in self.clips:
            raise ValueError(f'Video missing from frame manifest: {video}')
        frames, seen = [], set()
        for clip in sorted(self.clips[video], key=lambda c: c['start_time']):
            if float(clip.get('sampling_fps', 1)) != 1:
                raise ValueError(f"Expected 1 fps: {clip['clip_id']}")
            files = clip.get('frame_files')
            if files is None:
                folder = Path(clip['frame_path'])
                files = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg'))
            times = clip.get('frame_timestamps')
            if times is not None and len(times) != len(files):
                raise ValueError(f"Frame/timestamp count mismatch: {clip['clip_id']}")
            if clip.get('frame_count', len(files)) != len(files):
                raise ValueError(f"Missing frames: {clip['clip_id']}")
            for i, path in enumerate(files):
                match = re.search(r'_(\d{2,})(\d{2})(\d{2})$', Path(path).stem)
                if not match:
                    raise ValueError(f'Expected absolute HHMMSS JPEG filename: {path}')
                h, m, s = map(int, match.groups())
                t = h * 3600 + m * 60 + s
                if m >= 60 or s >= 60 or (times is not None and float(times[i]) != t):
                    raise ValueError(f'Inconsistent JPEG timestamp: {path}')
                if not clip['start_time'] <= t < clip['end_time'] or t in seen:
                    raise ValueError(f'Overlapping or out-of-clip frame: {path}')
                seen.add(t)
                frames.append(dict(timestamp=t, path=str(Path(path).resolve()), clip_id=clip['clip_id']))
        frames.sort(key=lambda f: f['timestamp'])
        if not frames or any(b['timestamp'] - a['timestamp'] != 1 for a, b in zip(frames, frames[1:])):
            raise ValueError(f'Missing/irregular 1 fps frame sequence: {video}')
        self.last_video, self.last_frames = video, frames
        return frames


def make_plan(row, index, caps, interval_convention='half-open'):
    reason, intervals = rule_check(row)
    plan = dict(uid=row['uid'], video_id=row['video_id'], split=row['split'],
                rule_rejection=reason, merged_intervals=intervals, passes={})
    if reason:
        return plan
    frames = index.frames(row['video_id'])
    clips = index.clips[row['video_id']]
    exported_end = max(c['end_time'] for c in clips)
    source_end = max(c.get('source_duration', exported_end) for c in clips)
    plan['coverage'] = dict(annotation_duration=row['duration'], exported_end=exported_end,
                            last_saved_timestamp=frames[-1]['timestamp'])
    # The exporter stops at floor(container duration); native CG-Bench durations
    # are rounded seconds. Do not mistake the unsaved fractional tail for a gap.
    if (frames[0]['timestamp'] != 0 or frames[-1]['timestamp'] < math.floor(exported_end) - 1
            or source_end - exported_end > 1):
        raise ValueError(f"Frame sequence does not cover video: {row['uid']}")
    if abs(row['duration'] - exported_end) > 1:
        try:
            track = index.probe_duration(row['video_id'])
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot verify frame coverage for {row['uid']}: {exc}") from exc
        expected_stop = min(math.floor(track['container_duration']), math.ceil(track['visual_end']))
        if (abs(row['duration'] - track['container_duration']) > 1
                or abs(exported_end - track['visual_end']) > 1
                or frames[-1]['timestamp'] < expected_stop - 1):
            raise ValueError(f"Frame sequence does not cover video: {row['uid']}")
        plan['coverage']['verified_source_tracks'] = track
        plan['coverage']['audio_only_tail_seconds'] = max(0, track['container_duration'] - track['visual_end'])
    inside, outside = partition_frames(frames, intervals, row['duration'], interval_convention)
    for cap in caps:
        plan['passes'][str(cap)] = {
            stage: dict(candidate_count=len(candidates), frames=uniform_sample(candidates, cap))
            for stage, candidates in [('supporting', inside), ('outside', outside)]}
    # Only selected JPEGs will be decoded, but all selected paths must exist.
    paths = {f['path'] for p in plan['passes'].values() for v in p.values() for f in v['frames']}
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f'Missing selected JPEG: {path}')
    return plan


def build_messages(row, frames, image_max_pixels, prompt_style='original'):
    # Never stringify the whole row: it contains the label and clue annotation.
    text = row['question'] + '\n\nOptions:\n' + '\n'.join(
        f'{label}. {value}' for label, value in sorted(row['options'].items()))
    content = [{'type': 'text', 'text': text}]
    for frame in frames:
        content.extend([{'type': 'text', 'text': f"\nFrame at {frame['timestamp']:g} seconds:"},
                        {'type': 'image', 'image': frame['path'],
                         'min_pixels': 4096, 'max_pixels': image_max_pixels}])
    content.append({'type': 'text', 'text': '\nAnswer with exactly one uppercase option letter. Do not explain.'})
    if prompt_style in ('frames-first', 'reasoned'):
        content = content[1:-1] + [content[0], content[-1]]
    elif prompt_style != 'original':
        raise ValueError('Unknown prompt style')
    if prompt_style == 'reasoned':
        content[-1] = {'type': 'text', 'text': '\nExamine the visual evidence carefully and reason briefly about the question. End with exactly "Answer: X", replacing X with one uppercase option letter.'}
    return [{'role': 'system', 'content': 'Answer the multiple-choice question using the provided information.'},
            {'role': 'user', 'content': content}]


def parse_answer(raw, options, prompt_style='original'):
    # Invalid/truncated generations must NOT count as wrong answers for retention.
    if prompt_style == 'reasoned':
        match = re.search(r'Answer:\s*([A-Z])\s*$', raw)
        return match.group(1) if match and match.group(1) in options else None
    match = re.fullmatch(r'\s*(?:\(([A-Z])\)|([A-Z]))[.]?\s*', raw)
    answer = (match.group(1) or match.group(2)) if match else None
    return answer if answer in options else None


class TransformersSolver:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for inference; --preview needs no GPU')
        self.args, self.torch = args, torch
        torch.manual_seed(args.seed)
        self.processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16,
            device_map='auto', attn_implementation='sdpa').eval()
        self.runtime = dict(torch=torch.__version__, transformers=transformers.__version__,
                            model_commit=getattr(self.model.config, '_commit_hash', None),
                            device_map={k: str(v) for k, v in getattr(self.model, 'hf_device_map', {}).items()})

    def predict(self, row, frames):
        from utils.frame_inference import prepare_vision_inputs
        torch, args = self.torch, self.args
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        began = time.perf_counter()
        messages = build_messages(row, frames, args.image_max_pixels, getattr(args, 'prompt_style', 'original'))
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        vision = prepare_vision_inputs([messages]) if frames else {}
        encoded = self.processor(text=[text], **vision, do_resize=False,
                                 truncation=False, return_tensors='pt')
        n = encoded['input_ids'].shape[1]
        config = getattr(self.model.config, 'text_config', self.model.config)
        context = getattr(config, 'max_position_embeddings', args.max_input_tokens + args.max_new_tokens)
        if n > args.max_input_tokens or n + args.max_new_tokens > context:
            raise ValueError(f'Input has {n} tokens; exceeds configured/model context. No frames were truncated.')
        encoded = encoded.to(self.model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            output = self.model.generate(**encoded, do_sample=False, num_beams=1,
                                         temperature=None, top_p=None, top_k=None,
                                         max_new_tokens=args.max_new_tokens,
                                         pad_token_id=self.processor.tokenizer.eos_token_id)
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
        tokens = output[0, n:]
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        return dict(raw_output=raw, input_tokens=n, output_tokens=len(tokens),
                    seconds=time.perf_counter() - began,
                    peak_allocated_gib={str(d): torch.cuda.max_memory_allocated(d) / 2**30
                                        for d in range(torch.cuda.device_count())},
                    peak_reserved_gib={str(d): torch.cuda.max_memory_reserved(d) / 2**30
                                       for d in range(torch.cuda.device_count())})


class VLLMSolver:
    """One GPU per process; native vLLM batching without custom model patches."""
    def __init__(self, args, **engine_options):
        import torch
        import transformers
        import vllm
        from transformers import AutoProcessor, AutoConfig
        from vllm import LLM
        self.args = args
        self.processor = AutoProcessor.from_pretrained(engine_options.get('tokenizer', args.model), revision=args.revision)
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        self.engine = LLM(
            model=args.model, revision=args.revision, dtype='bfloat16', tensor_parallel_size=1,
            max_model_len=args.max_input_tokens + args.max_new_tokens,
            max_num_seqs=args.batch_size, max_num_batched_tokens=32768,
            gpu_memory_utilization=args.gpu_memory_utilization,
            limit_mm_per_prompt={'image': max(args.frame_caps), 'video': 0},
            mm_processor_kwargs={'do_resize': False, 'min_pixels': 4096,
                                 'max_pixels': args.image_max_pixels},
            mm_processor_cache_gb=0, enable_prefix_caching=False, seed=args.seed,
            generation_config='vllm', **engine_options)
        self.sampling_cache = {}
        self.runtime = dict(torch=torch.__version__, transformers=transformers.__version__,
                            vllm=vllm.__version__, model_commit=getattr(config, '_commit_hash', None),
                            cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'))

    def sampling_for_options(self, options):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        # Only option labels enter the grammar; the gold answer is never supplied.
        labels = tuple(sorted(options)) if self.args.answer_decoding == 'choice' else ()
        if labels not in self.sampling_cache:
            constraint = StructuredOutputsParams(choice=list(labels)) if labels else None
            self.sampling_cache[labels] = SamplingParams(
                temperature=0, max_tokens=self.args.max_new_tokens, seed=self.args.seed,
                structured_outputs=constraint)
        return self.sampling_cache[labels]

    def predict_batch(self, items):
        from qwen_vl_utils import process_vision_info
        began = time.perf_counter()
        requests = []
        for row, frames in items:
            messages = build_messages(row, frames, self.args.image_max_pixels, getattr(self.args, 'prompt_style', 'original'))
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            request = dict(prompt=prompt)
            if frames:
                images, _ = process_vision_info([messages], image_patch_size=16)
                request['multi_modal_data'] = {'image': images}
            requests.append(request)
        # vLLM rejects overlong prompts; truncation is deliberately never enabled.
        sampling = [self.sampling_for_options(row['options']) for row, _ in items]
        outputs = self.engine.generate(requests, sampling, use_tqdm=False)
        elapsed = time.perf_counter() - began
        records = []
        for (row, _), output in zip(items, outputs):
            if (self.args.answer_decoding == 'choice'
                    and output.outputs[0].text not in row['options']):
                raise RuntimeError(f'Constrained decoder returned invalid option: {output.outputs[0].text!r}')
            n = len(output.prompt_token_ids)
            if n > self.args.max_input_tokens:
                raise ValueError(f'Input has {n} tokens; exceeds budget. No truncation allowed.')
            records.append(dict(raw_output=output.outputs[0].text, input_tokens=n,
                                output_tokens=len(output.outputs[0].token_ids),
                                seconds=elapsed / len(items), batch_seconds=elapsed,
                                batch_size=len(items), finish_reason=output.outputs[0].finish_reason))
        return records


class PendingPrediction(Exception):
    pass


def evaluate_window(jobs, infer_cached, infer_batch, batch_size):
    """Advance each independent QA only to its next needed stage; deduplicate caps."""
    while True:
        pending, decisions = {}, []
        def lookup(row, stage, frames):
            key, previous = infer_cached(row, stage, frames)
            if previous is None:
                pending.setdefault(key, (key, row, stage, frames))
                raise PendingPrediction
            return previous
        for row, plan, cap in jobs:
            try:
                decisions.append(evaluate_question(row, plan, cap, lookup))
            except PendingPrediction:
                decisions.append(None)
        if not pending:
            return decisions
        requests = list(pending.values())
        for start in range(0, len(requests), batch_size):
            infer_batch(requests[start:start + batch_size])


class Checkpoint:
    """Append-only stage cache, with recovery of an interrupted final write."""
    def __init__(self, path):
        self.path, self.records = path, {}
        if path.exists():
            with path.open('rb+') as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n'):
                        stream.seek(offset)
                        stream.truncate()
                        break
                    row = json.loads(line)
                    self.records[row['key']] = row

    def append(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.records[row['key']] = row


def evaluate_question(row, plan, cap, infer):
    """Keep only wrong/no-video, correct/inside, wrong/outside; errors unresolved."""
    result = dict(uid=row['uid'], video_id=row['video_id'], split=row['split'],
                  frame_cap=cap, stages={}, decision=None, reason=None)
    if plan.get('error'):
        result.update(decision='unresolved', reason='frame_data_error', error=plan['error'])
        return result
    if plan['rule_rejection']:
        result.update(decision='reject', reason=plan['rule_rejection'])
        return result
    for stage in STAGES:
        frames = [] if stage == 'no_evidence' else plan['passes'][str(cap)][stage]['frames']
        if stage != 'no_evidence' and not frames:
            result.update(decision='unresolved', reason=f'{stage}_no_saved_frames')
            return result
        prediction = infer(row, stage, frames)
        result['stages'][stage] = prediction
        if prediction['status'] != 'ok':
            result.update(decision='unresolved', reason=f'{stage}_{prediction["status"]}')
            return result
        correct = prediction['prediction'] == row['answer']
        if (stage == 'supporting' and not correct) or (stage != 'supporting' and correct):
            reasons = dict(no_evidence='answerable_without_video', supporting='clue_insufficient',
                           outside='answerable_outside_clue')
            result.update(decision='reject', reason=reasons[stage])
            return result
    result.update(decision='keep', reason='passed_all_filters')
    return result


def run(args, solver_factory=None):
    if args.answer_decoding == 'choice' and args.backend != 'vllm':
        raise ValueError('Choice decoding requires --backend vllm')
    if args.prompt_style == 'reasoned' and args.answer_decoding == 'choice':
        raise ValueError('Reasoned prompts require unconstrained decoding; a letter-only grammar would suppress reasoning')
    solver_factory = solver_factory or (VLLMSolver if args.backend == "vllm" else TransformersSolver)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args, solver_factory)


def run_locked(args, solver_factory):
    out = args.out
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ('out', 'limit', 'retry_errors')}
    config.update(version=VERSION, interval_convention='[start,end]' if args.interval_convention == 'closed' else '[start,end)', sampling='uniform-eligible-rank-endpoints',
                  fps=1, enable_thinking=False, backend=args.backend, dtype='bfloat16',
                  input_sha256={k: file_digest(getattr(args, k))
                                for k in ('annotations', 'split_file', 'frame_manifest')})
    config_path = out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output configuration/input hashes differ; choose a new --out')
    atomic_json(config_path, config)
    rows = load_questions(args.annotations, args.split_file)
    if args.uid:
        unknown = set(args.uid) - {r['uid'] for r in rows}
        if unknown:
            raise ValueError(f'Unknown UIDs: {sorted(unknown)}')
        rows = [r for r in rows if r['uid'] in args.uid]
    if args.split != 'all':
        rows = [r for r in rows if r['split'] == args.split]
    rows = sorted(rows, key=lambda r: (r['video_id'], r['uid']))
    rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_index]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No questions selected')
    index = FrameIndex(args.frame_manifest)
    cache, solver = Checkpoint(out / 'stages.jsonl'), None
    attempted = set()
    progress = ProgressReporter(out, len(rows), args.shard_index)
    progress.report()

    def infer_cached(row, stage, frames):
        signature = dict(uid=row['uid'], stage=stage, question=row['question'], options=row['options'],
                         frames=[(f['timestamp'], f['path'], Path(f['path']).stat().st_size,
                                  Path(f['path']).stat().st_mtime_ns) for f in frames])
        key = digest(signature)
        previous = cache.records.get(key)
        if previous and (previous['status'] == 'ok' or not args.retry_errors or key in attempted):
            return key, previous
        return key, None

    def infer_batch(requests):
        nonlocal solver
        if solver is None:
            progress.start_stage('batch', 'model_loading', 0)
            try:
                solver = solver_factory(args)
                runtime_path = out / 'runtime.json'
                if runtime_path.exists():
                    old_commit = json.loads(runtime_path.read_text()).get('model_commit')
                    if old_commit != solver.runtime.get('model_commit'):
                        raise ValueError('Resolved model commit changed; pin --revision or choose a new --out')
                atomic_json(runtime_path, solver.runtime)
            finally:
                progress.end_stage()
        attempted.update(r[0] for r in requests)
        progress.start_stage(','.join(r[1]['uid'] for r in requests),
                             '+'.join(sorted({r[2] for r in requests})),
                             sum(len(r[3]) for r in requests))
        try:
            items = [(row, frames) for _, row, _, frames in requests]
            outputs = (solver.predict_batch(items) if args.backend == 'vllm'
                       else [solver.predict(*item) for item in items])
            if len(outputs) != len(requests):
                raise RuntimeError('Backend returned wrong number of predictions')
        except Exception as exc:
            for key, row, stage, frames in requests:
                cache.append(dict(key=key, uid=row['uid'], stage=stage, frames=frames,
                                  prediction=None, status='error', error=f'{type(exc).__name__}: {exc}'))
            progress.report(status='error')
            raise
        finally:
            progress.end_stage()
        for (key, row, stage, frames), output in zip(requests, outputs):
            answer = parse_answer(output['raw_output'], row['options'], args.prompt_style)
            truncated = output.get('finish_reason') == 'length'
            record = dict(key=key, uid=row['uid'], stage=stage, frames=frames, **output,
                          prediction=answer, status='truncated_output' if truncated else 'ok' if answer is not None else 'invalid_output')
            cache.append(record)
            print(f"uid={row['uid']} stage={stage} frames={len(frames)} done "
                  f"status={record['status']} prediction={answer} seconds={output.get('seconds', 0):.2f}", flush=True)

    def infer(row, stage, frames):
        key, previous = infer_cached(row, stage, frames)
        if previous is None:
            infer_batch([(key, row, stage, frames)])
            previous = cache.records[key]
        return previous

    results = {cap: [] for cap in args.frame_caps}
    summary = dict(preview=args.preview, selected_questions=len(rows), frame_errors=0,
                   rules=Counter(), caps={})
    # Plans contain all selected paths even when a later stage will be skipped.
    window = []
    with (out / 'plans.jsonl.tmp').open('w') as plans:
        for number, row in enumerate(rows, 1):
            try:
                plan = make_plan(row, index, args.frame_caps, args.interval_convention)
            except (ValueError, OSError) as exc:
                plan = dict(uid=row['uid'], video_id=row['video_id'], split=row['split'],
                            rule_rejection=None, error=str(exc), passes={})
                summary['frame_errors'] += 1
            plans.write(json.dumps(plan) + '\n')
            summary['rules'][plan.get('rule_rejection') or 'passed_rules'] += 1
            if not args.preview and args.backend == 'vllm':
                window.extend((row, plan, cap) for cap in args.frame_caps)
                if number % args.question_window and number != len(rows):
                    continue
                decisions = evaluate_window(window, infer_cached, infer_batch, args.batch_size)
                for (_, _, cap), decision in zip(window, decisions):
                    results[cap].append(decision)
                window.clear()
            elif not args.preview:
                for cap in args.frame_caps:
                    results[cap].append(evaluate_question(row, plan, cap, infer))
            progress.report(completed=number)
    (out / 'plans.jsonl.tmp').replace(out / 'plans.jsonl')
    for cap, decisions in results.items():
        if args.preview:
            continue
        folder = out / f'cap_{cap}'
        folder.mkdir(exist_ok=True)
        write_jsonl(folder / 'decisions.jsonl', decisions)
        kept = {d['uid'] for d in decisions if d['decision'] == 'keep'}
        write_jsonl(folder / 'retained_questions.jsonl', (r for r in rows if r['uid'] in kept))
        for split in sorted({r['split'] for r in rows}):
            # Split names come from a trusted manifest, but must not become paths.
            if not re.fullmatch(r'[A-Za-z0-9_-]+', split):
                raise ValueError(f'Unsafe split name: {split}')
            write_jsonl(folder / f'{split}.jsonl', (r for r in rows if r['uid'] in kept and r['split'] == split))
        summary['caps'][str(cap)] = dict(decisions=dict(Counter(d['decision'] for d in decisions)),
                                        reasons=dict(Counter(d['reason'] for d in decisions)))
    if not args.preview and len(args.frame_caps) > 1:
        comparison = []
        for i, row in enumerate(rows):
            states = {str(cap): results[cap][i]['decision'] for cap in args.frame_caps}
            comparison.append(dict(uid=row['uid'], decisions=states, disagree=len(set(states.values())) > 1))
        write_jsonl(out / 'comparison.jsonl', comparison)
        summary['cap_disagreements'] = sum(r['disagree'] for r in comparison)
    summary['status'] = ('needs_review' if summary['frame_errors'] or any(
        d['decision'] == 'unresolved' for values in results.values() for d in values) else 'complete')
    atomic_json(out / 'summary.json', summary)
    progress.report(completed=len(rows), status=summary['status'])
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, default=Path('/data1/ccchu/dataset/CG-Bench/data/cgbench.json'))
    p.add_argument('--split-file', type=Path, default=ROOT / 'outputs/cgbench/simple_frames/all.jsonl',
                   help='Existing normalized QA JSONL; imports only UID/video/split assignments')
    p.add_argument('--frame-manifest', type=Path,
                   default=Path('/data1/ccchu/dataset/CG-Bench/merit-data/evidence_pool.jsonl'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frame-caps', type=int, nargs='+', default=[64, 256])
    p.add_argument('--preview', action='store_true', help='Write rules/frame-selection plans without loading a model')
    p.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--revision', default='main', help='Pin a model commit for reproducibility')
    p.add_argument('--image-max-pixels', type=int, default=65536)
    p.add_argument('--interval-convention', choices=['half-open', 'closed'], default='half-open')
    p.add_argument('--prompt-style', choices=['original', 'frames-first', 'reasoned'], default='original')
    p.add_argument('--max-input-tokens', type=int, default=65536)
    p.add_argument('--max-new-tokens', type=int, default=32)
    p.add_argument('--backend', choices=['transformers', 'vllm'], default='transformers')
    p.add_argument('--answer-decoding', choices=['unconstrained', 'choice'], default='unconstrained',
                   help='choice enforces one question-specific valid option label (vLLM only)')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--question-window', type=int, default=32)
    p.add_argument('--gpu-memory-utilization', type=float, default=.85)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split', default='all')
    p.add_argument('--uid', action='append', help='Restrict to this UID; repeat for multiple questions')
    p.add_argument('--limit', type=int, help='Limit after stable video/UID ordering and sharding; can be increased on resume')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--retry-errors', action='store_true', help='Retry cached errors/invalid outputs on resume')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if (any(k < 1 for k in args.frame_caps) or len(set(args.frame_caps)) != len(args.frame_caps)
            or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards
            or args.image_max_pixels < 4096 or args.max_input_tokens < 1 or args.max_new_tokens < 1
            or args.batch_size < 1 or args.question_window < 1
            or not 0 < args.gpu_memory_utilization < 1
            or (args.limit is not None and args.limit < 1)):
        p.error('Invalid frame caps, shard configuration, pixel/token budget, or limit')
    summary = run(args)
    return 2 if summary['status'] == 'needs_review' else 0


if __name__ == '__main__':
    sys.exit(main())
