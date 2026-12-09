"""CG-Bench/LVBench JPEG evidence with simple or MERIT retrieval.

No final solver is invoked. Heavy dependencies are imported only during inference.
See CONSTRUCT_EVIDENCE.md for the export contract and intentional differences.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import queue
import time
import traceback
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import retrieval as prep
from scripts.extract_keys import LocalQwen

KEYS = ('event_key', 'object_key', 'sum_key')
VERSION = 2


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def expose_shared_pool(output_dir, source, pool):
    """Give every run the same pool entry point without copying shared data."""
    target = output_dir / 'evidence_pool.jsonl'
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve() and digest(read_jsonl(target)) != digest(pool):
            raise ValueError('Existing output pool differs; choose a new --out')
        return
    target.symlink_to(os.path.relpath(source.resolve(), output_dir.resolve()))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def append_jsonl(path, value):
    with path.open('a') as out:
        out.write(json.dumps(value, ensure_ascii=False) + '\n')
        out.flush()
        os.fsync(out.fileno())


def hhmmss_seconds(value):
    value = str(value)
    if len(value) != 6 or not value.isdigit():
        raise ValueError(f'Expected HHMMSS timestamp: {value}')
    return int(value[:2])*3600 + int(value[2:4])*60 + int(value[4:])


def load_questions(path, seed=42, test_ratio=0.2):
    if Path(path).name != 'cgbench.json':
        raise ValueError('Expected native cgbench.json')
    return prep.load_cgbench_questions(SimpleNamespace(
        data_dir=Path(path).parent, seed=seed, test_ratio=test_ratio))


def build_base_pool(memory_dir, selected_videos=None, retriever='merit', captions_dir=None):
    """Join captions (and MERIT-only keys) to the native JPEG manifest by time."""
    memory_dir = Path(memory_dir)
    if captions_dir is None:
        repaired = memory_dir / 'caption_repair' / 'captions_repaired'
        captions_dir = repaired if repaired.is_dir() else memory_dir / 'captions'
    captions_dir = Path(captions_dir)
    result, by_video, seen = [], {}, set()
    for frame in read_jsonl(memory_dir / 'evidence_pool.jsonl'):
        vid = frame['video_id']
        if selected_videos is not None and vid not in selected_videos:
            continue
        if vid not in by_video:
            def indexed(path):
                rows = json.loads(path.read_text())
                mapping = {}
                for row in rows:
                    start = hhmmss_seconds(row['start_time'])
                    if start in mapping:
                        raise ValueError(f'Duplicate caption/key interval: {path}/{start}')
                    mapping[start] = row
                return mapping
            captions = indexed(captions_dir / f'{vid}.json')
            keys = indexed(memory_dir / 'keys' / f'{vid}.json') if retriever == 'merit' else {}
            by_video[vid] = captions, keys
        captions, keys = by_video[vid]
        start = float(frame['start_time'])
        caption = captions.get(start, {}).get('text')
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f'Missing caption for {vid}/{start}')
        key_fields = {}
        if retriever == 'merit':
            key_row = keys.get(start, {})
            if any(not isinstance(key_row.get(k), str) or not key_row[k].strip() for k in KEYS):
                raise ValueError(f'Missing MERIT keys for {vid}/{start}')
            if key_row.get('text') != caption:
                raise ValueError(f'Keys do not match caption for {vid}/{start}; regenerate keys')
            key_fields = {k: key_row[k] for k in KEYS}
        folder = Path(frame['frame_path'])
        if not folder.is_absolute():
            folder = memory_dir / folder
        folder = folder.resolve()
        files = sorted(str(f) for f in folder.glob('*.jpg') if not f.name.endswith('.tmp.jpg'))
        if not files or len(files) != frame.get('frame_count', len(files)):
            raise ValueError(f'Missing/incomplete frames: {folder}')
        if frame['clip_id'] in seen:
            raise ValueError(f'Duplicate clip ID: {frame["clip_id"]}')
        seen.add(frame['clip_id'])
        result.append(dict(clip_id=frame['clip_id'], video_id=vid,
            clip_index=frame.get('clip_index', int(start // 30)),
            start_time=start, end_time=float(frame['end_time']), timestamp=frame['timestamp'],
            media_type='frames', caption=caption, frame_path=str(folder),
            frame_files=files, frame_count=len(files), **key_fields,
            **({'source_id': frame['source_id']} if frame.get('source_id') is not None else {})))
    result.sort(key=lambda r: (r['video_id'], r['start_time']))
    if not result:
        raise ValueError('No base evidence selected')
    missing = (selected_videos or set()) - {r['video_id'] for r in result}
    if missing:
        raise ValueError(f'Videos missing from frame pool: {sorted(missing)}')
    return result


def validate_pool(pool, questions, retriever):
    seen = set()
    for clip in pool:
        if clip['clip_id'] in seen:
            raise ValueError(f'Duplicate clip ID: {clip["clip_id"]}')
        seen.add(clip['clip_id'])
        if clip.get('media_type') != 'frames' or 'clip_path' in clip:
            raise ValueError('Expected a native JPEG pool; rebuild with --stage pool')
        if not isinstance(clip.get('caption'), str) or not clip['caption'].strip():
            raise ValueError(f'Missing caption: {clip["clip_id"]}')
        files = clip.get('frame_files', [])
        if not files or any(Path(f).suffix.lower() not in ('.jpg', '.jpeg') or not Path(f).is_file() for f in files):
            raise ValueError(f'Missing JPEGs: {clip["clip_id"]}')
        if retriever == 'merit' and any(not clip.get(k) for k in KEYS):
            raise ValueError(f'Missing MERIT keys: {clip["clip_id"]}')
    missing = {q['video_id'] for q in questions} - {c['video_id'] for c in pool}
    if missing:
        raise ValueError(f'Missing videos: {sorted(missing)}')


def load_dataset_questions(args):
    if getattr(args, 'questions', None):
        if args.dataset != 'cgbench':
            raise ValueError('--questions currently supports normalized CG-Bench JSONL only')
        native = {q['uid']: q for q in load_questions(args.data_dir/'cgbench.json', args.seed, args.test_ratio)}
        rows = read_jsonl(args.questions)
        seen, splits = set(), {}
        if not rows:
            raise ValueError('Selected questions file is empty')
        for row in rows:
            uid = row['uid']
            if uid in seen or uid not in native:
                raise ValueError(f'Duplicate or unknown selected question: {uid}')
            seen.add(uid)
            for key in ('video_id', 'question', 'options', 'answer', 'clue_intervals'):
                if row[key] != native[uid][key]:
                    raise ValueError(f'Selected question differs from native CG-Bench: {uid}/{key}')
            vid, split = row['video_id'], row['split']
            if split not in ('train', 'test') or splits.setdefault(vid, split) != split:
                raise ValueError(f'Invalid or overlapping source-video split: {vid}')
        # Preserve the supplied cohort and splits; never resplit filtered QA.
        return rows
    if args.dataset == 'cgbench':
        return load_questions(args.data_dir/'cgbench.json', args.seed, args.test_ratio)
    rows = prep.load_questions(args, write_output=False)
    for row in rows:
        if not 2 <= len(row['options']) <= 26 or row['answer'] not in row['options']:
            raise ValueError(f'Invalid LVBench choices/answer: {row["uid"]}')
        start, end = row['gold_start_time'], row['gold_end_time']
        row['clue_intervals'] = [] if start is None or end is None else [[start, end]]
    return rows


def gold_ids(question, clips):
    """Any positive overlap with any CG-Bench clue interval; no gold injection."""
    return [c['clip_id'] for c in clips if any(
        (c['start_time'] <= start < c['end_time']) if start == end else
        min(c['end_time'], end) > max(c['start_time'], start)
        for start, end in question['clue_intervals'])]


def selected_frames(clip, round_num, rank):
    count = 6 if round_num == 1 or (round_num == 2 and rank <= 5) else (0 if round_num == 2 else 1)
    files = clip['frame_files']
    count = min(count, len(files))
    if count == 0:
        return []
    if count == 1:
        return [files[len(files)//2]]
    return [files[int(i*(len(files)-1)/(count-1))] for i in range(count)]


def parse_json_response(text):
    # Accept JSON fences, but never silently turn malformed output into "stop".
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < start:
        raise ValueError('Expected a JSON object')
    value = json.loads(text[start:end+1])
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


class TruncatedOutput(ValueError):
    """Generation exhausted its adaptive budget; do not repeat the same request."""


class TextLLM:
    def __init__(self, args):
        self.backend = LocalQwen(args.llm_model, args.attn_implementation)
        self.max_input = args.llm_max_input_tokens
        self.max_output = args.llm_max_new_tokens

    def __call__(self, prompt):
        tokenizer = self.backend.tokenizer
        tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
        available = self.max_input - len(tokens)
        if available < self.max_output:
            raise ValueError(f'Retrieval LLM context budget exceeded: {len(tokens)} input tokens')
        budget = self.max_output
        ceiling = min(2048, available)
        while True:
            text, ended = self.backend.generate([prompt], budget)[0]
            if ended:
                return text
            if budget >= ceiling:
                raise TruncatedOutput(f'Retrieval LLM output truncated before EOS at {budget} tokens; '
                                      f'partial response: {text[:2000]!r}')
            next_budget = min(budget * 2, ceiling)
            print(f'Output truncated at {budget} tokens; retrying with {next_budget}.',
                  file=sys.stderr, flush=True)
            budget = next_budget


def request_json(llm, prompt, validate, attempts=3):
    error = None
    response = ''
    for attempt in range(attempts):
        try:
            feedback = (f'\nPrevious output invalid: {error}.\nPrevious response:\n{response[:2000]}'
                        '\nCorrect the response to match the requested JSON schema.' if attempt else '')
            response = llm(prompt + feedback)
            value = parse_json_response(response)
            validate(value)
            return value
        except TruncatedOutput:
            # TextLLM has already retried with larger budgets. Summary callers
            # can now fall back to smaller neighborhoods without nine retries.
            raise
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
            print(f'JSON attempt {attempt+1}/{attempts}: {error}', file=sys.stderr, flush=True)
    raise ValueError(f'Invalid LLM response after {attempts} attempts: {error}; '
                     f'last response: {response[:2000]!r}')


def summarize_neighborhoods(llm, task, neighborhoods):
    """Explicitly label batches; recover schema failures with isolated summaries."""
    labeled = {f'clip_{i+1}': group for i, group in enumerate(neighborhoods)}
    schema = {key: '<relevant information, or empty string>' for key in labeled}
    prompt = ('Extract only information relevant to the question from each caption neighborhood. '
              'Each value must be a concise 1–3 sentence summary or an empty string if irrelevant. '
              'Do not invent details. Use the outer clip_N labels, not the source clip_id values. '
              'Return exactly this JSON structure with string values (no nulls or nested objects): '
              + json.dumps(schema) + '\nTask: ' + task + '\nNeighborhoods: ' + json.dumps(labeled))

    def validate(value):
        missing = sorted(set(labeled) - set(value))
        extra = sorted(set(value) - set(labeled))
        invalid = {k: type(value[k]).__name__ for k in labeled
                   if k in value and not isinstance(value[k], str)}
        if missing or invalid:
            raise ValueError(f'Summary schema mismatch: missing={missing}, extra={extra}, nonstring={invalid}')

    try:
        value = request_json(llm, prompt, validate)
        extra = sorted(set(value) - set(labeled))
        if extra:
            print(f'Ignoring unrequested summary keys: {extra}', file=sys.stderr, flush=True)
        return {key: value[key] for key in labeled}
    except ValueError as exc:
        print(f'Batched summaries failed; retrying each neighborhood separately. {exc}',
              file=sys.stderr, flush=True)

    def validate_single(value):
        if set(value) != {'summary'} or not isinstance(value['summary'], str):
            raise ValueError('Return exactly {"summary": "text or empty string"}')

    result = {}
    for key, group in labeled.items():
        single_prompt = ('Extract information relevant to the question from this one caption neighborhood. '
                         'Return only JSON {"summary":"..."}. Use a concise 1–3 sentence string, '
                         'or an empty string if irrelevant. Do not invent details.\nTask: ' + task +
                         '\nNeighborhood: ' + json.dumps(group))
        result[key] = request_json(llm, single_prompt, validate_single)['summary']
    return result


def construct_question(question, clips, ranker, llm, schedule):
    """Pure orchestration; injectable ranker and LLM allow GPU-free tests."""
    task = json.dumps({'question': question['question'], 'choices': question['options']}, ensure_ascii=False)
    evidence, history, seen_texts, candidates = [], [], set(), []
    for round_num, top_k in enumerate(schedule, 1):
        prompt = ('Decide whether to search video memory or stop collecting evidence. '
                  'Return JSON {"decision":"search","search_query":"keyword phrase"} '
                  'or {"decision":"answer"}. Do not answer the question. '
                  + ('You must search because no evidence has been collected. ' if not evidence else '')
                  + '\nTask: ' + task + '\nText retrieval history: ' + json.dumps(history))

        def validate_decision(value):
            if value.get('decision') not in ('search', 'answer'):
                raise ValueError('decision must be search or answer')
            if value['decision'] == 'answer' and not evidence:
                raise ValueError('Must search before stopping')
            if value['decision'] == 'search' and not isinstance(value.get('search_query'), str):
                raise ValueError('Missing search_query')
            if value['decision'] == 'search' and not value['search_query'].strip():
                raise ValueError('Empty search_query')

        decision = request_json(llm, prompt, validate_decision)
        if decision['decision'] == 'answer':
            history.append({'round': round_num, 'decision': 'answer'})
            break
        query = decision['search_query']
        ranked = ranker(query)
        selected = []
        for index, score, key_type in ranked:
            clip = clips[index]
            if clip['caption'] in seen_texts:
                continue
            seen_texts.add(clip['caption'])
            selected.append((index, float(score), key_type))
            if len(selected) == top_k:
                break
        if not selected:
            history.append({'round': round_num, 'decision': 'exhausted', 'search_query': query})
            break
        neighborhoods = []
        for index, _, _ in selected:
            neighborhoods.append([{'clip_id': c['clip_id'], 'timestamp': c['timestamp'], 'caption': c['caption']}
                                  for c in clips[max(0,index-2):index+3]])
        summaries = summarize_neighborhoods(llm, task, neighborhoods)
        round_text = []
        for rank, (index, score, key_type) in enumerate(selected, 1):
            clip = clips[index]
            info = summaries[f'clip_{rank}']
            item = {k: clip[k] for k in ('clip_id','video_id','timestamp','start_time','end_time','caption')}
            item.update(evidence_id=f'E{len(evidence)+1}', round=round_num, round_rank=rank,
                        retrieval_score=score, matched_key=key_type, filtered_info=info,
                        neighbor_clip_ids=[c['clip_id'] for c in neighborhoods[rank-1]],
                        frame_paths=selected_frames(clip, round_num, rank))
            evidence.append(item)
            candidates.append(dict(clip_id=clip['clip_id'], rank=len(candidates)+1, score=score,
                                   round=round_num, round_rank=rank))
            round_text.append(dict(timestamp=clip['timestamp'], caption=clip['caption'], filtered_info=info))
        history.append(dict(round=round_num, decision='search', search_query=query, retrieved_content=round_text))
    if not evidence:
        raise ValueError(f'No evidence for {question["uid"]}')
    return {**question, 'gold_evidence_ids': gold_ids(question, clips),
            'evidence': evidence, 'round_history': history, 'candidates': candidates}


class Embeddings:
    def __new__(cls, args):
        if getattr(args, 'embedding_backend', 'qwen-text') == 'wemm':
            from utils.wemm_embedding import WeMMEmbeddings
            return WeMMEmbeddings(args)
        return super().__new__(cls)

    def __init__(self, args):
        from transformers import AutoModel, AutoTokenizer
        self.args = SimpleNamespace(embedding_batch_size=args.embedding_batch_size,
                                   embedding_max_length=args.embedding_max_length,
                                   embedding_device=args.embedding_device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.embedding_model, padding_side='left')
        self.model = AutoModel.from_pretrained(args.embedding_model, dtype='auto',
                    attn_implementation='sdpa').to(args.embedding_device).eval()

    def encode(self, texts):
        return prep._encode_texts(self.model, self.tokenizer, texts, self.args)


def load_checkpoint(path, signature):
    """Recover only an interrupted final write; never ignore interior corruption."""
    completed = {}
    if not path.exists():
        return completed
    with path.open('r+b') as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b'\n') or handle.read(1):
                    raise ValueError(f'Corrupt checkpoint record at byte {offset}')
                handle.seek(offset)
                handle.truncate()
                handle.flush()
                os.fsync(handle.fileno())
                print(f'Removed interrupted final checkpoint write at byte {offset}', flush=True)
                break
            if row['signature'] != signature:
                raise ValueError('Existing retrieval checkpoint uses different inputs/settings; choose a new --out')
            result = row['result']
            uid = result['uid']
            if uid in completed:
                raise ValueError(f'Duplicate checkpoint uid: {uid}')
            completed[uid] = result
            if not line.endswith(b'\n'):
                handle.seek(0, 2)
                handle.write(b'\n')
                handle.flush()
                os.fsync(handle.fileno())
                break
    return completed


def frame_evidence(clip, position, frames_per_clip=6, frame_sampler=None):
    """Caption/JPEG evidence in display order; retrieval scores are added separately."""
    files = clip['frame_files']
    count = min(frames_per_clip, len(files))
    if count < 1:
        raise ValueError(f"No JPEG frames for {clip['clip_id']}")
    images = ([files[len(files)//2]] if count == 1 else
              [files[int(i*(len(files)-1)/(count-1))] for i in range(count)])
    item = {k: clip[k] for k in ('clip_id','video_id','timestamp','start_time','end_time','caption')}
    if clip.get('source_id') is not None:
        item['source_id'] = clip['source_id']
    item.update(evidence_id=f'E{position}', round=1, round_rank=position,
                filtered_info='', frame_paths=images)
    if frame_sampler is not None:
        item['frame_paths'], item['frame_sampling'] = frame_sampler.select(clip, frames_per_clip)
    return item


def simple_result(question, clips, ranked, frames_per_clip=6, frame_sampler=None):
    evidence, candidates = [], []
    for rank, (index, score) in enumerate(ranked, 1):
        clip = clips[index]
        item = frame_evidence(clip, rank, frames_per_clip, frame_sampler)
        item.update(retrieval_rank=rank, retrieval_score=float(score))
        evidence.append(item)
        candidates.append(dict(clip_id=clip['clip_id'], rank=rank, score=float(score)))
    if not evidence:
        raise ValueError(f'No evidence for {question["uid"]}')
    return {**question, 'retriever': 'simple', 'gold_evidence_ids': gold_ids(question, clips),
            'evidence': evidence, 'round_history': [], 'candidates': candidates}


def simple_clip_text(clip):
    return f"Video clip evidence.\nTimestamp: {clip['timestamp']}\nVisual caption: {clip['caption']}"


def simple_query_text(row):
    options = '\n'.join(f'({k}) {v}' for k, v in row['options'].items())
    return f"Instruct: {prep.DEFAULT_RETRIEVAL_INSTRUCTION}\nQuery: {row['question']}\n{options}"


def simple_text_fingerprint(model, max_length, texts):
    return digest(['simple', model, max_length, texts])


def simple_video_results(args, clips, questions, embeddings):
    import numpy as np
    sampler = None
    if getattr(args, 'frame_sampler', 'uniform') == 'mdf':
        if not hasattr(embeddings, '_mdf_sampler'):
            from utils.mdf_sampling import MDFSampler
            embeddings._mdf_sampler = MDFSampler(args)
        sampler = embeddings._mdf_sampler
    clips = sorted(clips, key=lambda c: (c['start_time'], c['clip_id']))
    texts = [simple_clip_text(c) for c in clips]
    fingerprint = simple_text_fingerprint(args.embedding_model, args.embedding_max_length, texts)
    if getattr(args, 'embedding_backend', 'qwen-text') == 'wemm':
        fingerprint = digest(['wemm-ordered-images-v1', fingerprint,
                              args.embedding_frames_per_clip, args.embedding_image_max_pixels,
                              [[(str(p), Path(p).stat().st_size, Path(p).stat().st_mtime_ns)
                                for p in c['frame_files']] for c in clips]])
    cache = args.out / 'embeddings' / f'{fingerprint}.npy'
    if cache.exists():
        matrix = np.load(cache, allow_pickle=False)
    else:
        matrix = (embeddings.encode_clips(clips) if
                  getattr(args, 'embedding_backend', 'qwen-text') == 'wemm'
                  else embeddings.encode(texts))
        temporary = cache.with_suffix(f'.{os.getpid()}.tmp')
        with temporary.open('wb') as handle:
            np.save(handle, matrix)
        temporary.replace(cache)
    if matrix.ndim != 2 or matrix.shape[0] != len(clips) or not np.isfinite(matrix).all():
        raise ValueError(f'Invalid embedding cache: {cache}')
    queries = [simple_query_text(q) for q in questions]
    vectors = embeddings.encode(queries)
    for question, vector in zip(questions, vectors):
        scores = matrix @ vector
        ranked = [(int(i), float(scores[i])) for i in np.argsort(-scores, kind='stable')[:args.topk[0]]]
        yield simple_result(question, clips, ranked, args.frames_per_clip, sampler)


def export_results(args, results):
    rows = [{k:v for k,v in r.items() if k != 'candidates'} for r in results]
    for split in ('all', 'train', 'test'):
        prep._write_jsonl_atomic([r for r in rows if split == 'all' or r['split'] == split],
                                args.out / f'{split}.jsonl')
    prep._write_jsonl_atomic([dict(uid=r['uid'],video_id=r['video_id'],candidates=r['candidates'])
                             for r in results], args.out/'retrieved.jsonl')


def import_simple_results(args, pool, questions):
    """Repackage completed rankings without models; reject foreign/duplicate clip IDs."""
    records = read_jsonl(args.retrieved)
    lookup = {str(r['uid']): r for r in records}
    if len(lookup) != len(records):
        raise ValueError('Duplicate question IDs in retrieved file')
    by_video = {}
    for c in pool:
        by_video.setdefault(c['video_id'], []).append(c)
    results = []
    for question in questions:
        if question['uid'] not in lookup:
            raise ValueError(f'Missing retrieved question: {question["uid"]}')
        record = lookup[question['uid']]
        if record['video_id'] != question['video_id']:
            raise ValueError('Retrieved question video mismatch')
        clips = by_video[question['video_id']]
        indices = {c['clip_id']: i for i,c in enumerate(clips)}
        candidates = sorted(record['candidates'], key=lambda c:c['rank'])[:args.topk[0]]
        ids = [c['clip_id'] for c in candidates]
        if len(set(ids)) != len(ids) or any(c not in indices for c in ids):
            raise ValueError(f'Invalid retrieved clip IDs for {question["uid"]}')
        if any(not math.isfinite(c['score']) for c in candidates):
            raise ValueError('Invalid retrieval score')
        results.append(simple_result(question, clips,
            [(indices[c['clip_id']], c['score']) for c in candidates], args.frames_per_clip))
    export_results(args, results)
    atomic_json(args.out/'retrieval_config.json', dict(retriever='simple',
        imported_from=str(args.retrieved.resolve()), source_sha256=digest(records),
        pool=digest(pool), questions=digest(questions), topk=args.topk,
        frames_per_clip=args.frames_per_clip))


def video_results(args, clips, questions, embeddings, llm):
    if args.retriever == 'simple':
        yield from simple_video_results(args, clips, questions, embeddings)
        return
    import numpy as np
    clips = sorted(clips, key=lambda c: (c['start_time'], c['clip_id']))
    texts = [c[k] for c in clips for k in KEYS]
    fingerprint = digest([args.embedding_model,args.embedding_max_length,texts])
    cache = args.out / 'embeddings' / f'{fingerprint}.npy'
    if cache.exists():
        matrix = np.load(cache, allow_pickle=False)
    else:
        matrix = embeddings.encode(texts)
        temporary = cache.with_suffix(f'.{os.getpid()}.tmp')
        with temporary.open('wb') as handle:
            np.save(handle, matrix)
        temporary.replace(cache)
    if matrix.ndim != 2 or matrix.shape[0] != len(clips)*3 or not np.isfinite(matrix).all():
        raise ValueError(f'Invalid embedding cache: {cache}')

    def ranker(query):
        scores = (matrix @ embeddings.encode([query])[0]).reshape(len(clips), 3)
        best = scores.argmax(axis=1)
        maxima = scores.max(axis=1)
        return [(int(i), float(maxima[i]), KEYS[best[i]])
                for i in np.argsort(-maxima, kind='stable')]

    for question in questions:
        try:
            result = construct_question(question, clips, ranker, llm, args.topk)
        except Exception as exc:
            raise RuntimeError(f'Question {question["uid"]}: {exc}') from exc
        result['retriever'] = 'merit'
        result['construction_version'] = 4
        result['summary_schema_policy'] = 'require_requested_strings_ignore_extra_keys'
        result['generation_policy'] = dict(initial_max_new_tokens=args.llm_max_new_tokens,
            maximum_retry_tokens=2048, bounded_by_context=True)
        yield result


def gpu_worker(device, args, jobs, results):
    """One isolated embedding model (plus MERIT LLM) per GPU."""
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    args.embedding_device = 'cuda:0'
    try:
        print(f'GPU {device}: loading {args.retriever} retrieval models', flush=True)
        embeddings = Embeddings(args)
        llm = TextLLM(args) if args.retriever == 'merit' else None
        while True:
            job = jobs.get()
            if job is None:
                break
            clips, questions = job
            print(f'GPU {device}: {questions[0]["video_id"]}, {len(clips)} clips, {len(questions)} questions', flush=True)
            for result in video_results(args, clips, questions, embeddings, llm):
                results.put(('result', result))
        results.put(('done', device))
    except BaseException:
        results.put(('error', {'gpu': device, 'error': traceback.format_exc()}))


def parallel_results(args, jobs_list, devices, worker_target=gpu_worker):
    """Dynamically distribute whole videos; drain results while workers are alive."""
    ctx = multiprocessing.get_context('spawn')
    jobs = ctx.Queue()
    results = ctx.Queue(maxsize=max(2, len(devices)*2))
    workers = []
    completed_normally = False
    try:
        for device in devices:
            process = ctx.Process(target=worker_target, args=(device,args,jobs,results))
            process.start()
            workers.append(process)
        for job in jobs_list:
            jobs.put(job)
        for _ in workers:
            jobs.put(None)
        finished = set()
        while len(finished) < len(workers):
            try:
                kind, payload = results.get(timeout=1)
            except queue.Empty:
                failed = [(devices[i],p.exitcode) for i,p in enumerate(workers)
                          if devices[i] not in finished and p.exitcode is not None]
                if failed:
                    raise RuntimeError(f'GPU workers exited without completion: {failed}')
                continue
            if kind == 'result':
                yield payload
            elif kind == 'done':
                finished.add(payload)
            else:
                raise RuntimeError(f'GPU worker failed: {payload}')
        completed_normally = True
    finally:
        # A done message precedes process exit. Give successful workers time to
        # flush queue feeders and run library/semaphore finalizers before killing.
        if completed_normally:
            deadline = time.monotonic() + 10
            for process in workers:
                process.join(timeout=max(0, deadline - time.monotonic()))
        for process in workers:
            if process.is_alive():
                process.terminate()
        for process in workers:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
        # On failure queued jobs may have no reader; joining that feeder hangs.
        if not completed_normally:
            jobs.cancel_join_thread()
        jobs.close()
        if completed_normally:
            jobs.join_thread()
        results.close()
        results.join_thread()


def retrieval_devices(args):
    value = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not value or value == '-1':
        return []
    devices = [v.strip() for v in value.split(',')]
    if not all(devices) or len(set(devices)) != len(devices):
        raise ValueError('GPU IDs must be distinct, nonempty comma-separated values')
    return devices


def retrieve_questions(args, pool, questions):
    by_video = {}
    for clip in pool:
        by_video.setdefault(clip['video_id'], []).append(clip)
    for question in questions:
        if question['video_id'] not in by_video:
            raise ValueError(f'No pool for question {question["uid"]}')
    settings = ['embedding_model','embedding_max_length','topk','retriever']
    if getattr(args, 'embedding_backend', 'qwen-text') == 'wemm':
        settings += ['embedding_backend', 'embedding_frames_per_clip', 'embedding_image_max_pixels']
    settings += (['frames_per_clip'] if args.retriever == 'simple' else
                 ['llm_model','llm_max_input_tokens','llm_max_new_tokens','attn_implementation'])
    config = {'version': VERSION, 'pool': digest(pool), 'questions': digest(questions),
              **{k: getattr(args,k) for k in settings}}
    if getattr(args, 'frame_sampler', 'uniform') == 'mdf':
        from utils.mdf_sampling import sampling_config
        config['frame_sampling'] = sampling_config(args)
    signature = digest(config)
    checkpoint = args.out / 'question_evidence.checkpoint.jsonl'
    completed = load_checkpoint(checkpoint, signature)
    known = {q['uid'] for q in questions}
    if set(completed) - known:
        raise ValueError('Checkpoint contains unexpected question IDs')
    pending = {}
    for question in questions:
        if question['uid'] not in completed:
            pending.setdefault(question['video_id'], []).append(question)
    if pending:
        (args.out/'embeddings').mkdir(exist_ok=True)
        jobs = [(by_video[vid], rows) for vid, rows in pending.items()]
        devices = retrieval_devices(args)
        if devices:
            # Even one explicit GPU is isolated so physical IDs map consistently.
            iterator = parallel_results(args, jobs, devices[:len(jobs)])
        else:
            embeddings = Embeddings(args)
            llm = TextLLM(args) if args.retriever == 'merit' else None
            iterator = (result for clips, rows in jobs
                        for result in video_results(args, clips, rows, embeddings, llm))
        try:
            for result in iterator:
                if result['uid'] in completed or result['uid'] not in known:
                    raise ValueError(f'Duplicate or unexpected worker result: {result["uid"]}')
                append_jsonl(checkpoint, {'signature': signature, 'result': result})
                completed[result['uid']] = result
                print(f'{len(completed)}/{len(questions)}: {result["uid"]}, {len(result["evidence"])} evidence clips', flush=True)
        except Exception as exc:
            append_jsonl(args.out/'question_evidence.errors.jsonl',
                         dict(error=str(exc), recovery_version=4, saved_at=time.time()))
            raise
        finally:
            iterator.close()
    results = [completed[q['uid']] for q in questions]
    export_results(args, results)
    atomic_json(args.out/'retrieval_config.json', {**config, 'runtime': {
        'construction_version': 4, 'max_retry_tokens': 2048, 'gpus': retrieval_devices(args),
        'embedding_batch_size': getattr(args, 'embedding_batch_size', None),
        'embedding_memory_limit_gb': getattr(args, 'embedding_memory_limit_gb', None)}})


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['cgbench', 'lvbench'], default='cgbench')
    ap.add_argument('--data-dir', type=Path, default=Path('/data1/ccchu/dataset/CG-Bench/data'))
    ap.add_argument('--memory-dir', type=Path, default=Path('/data1/ccchu/dataset/CG-Bench/merit-data'))
    ap.add_argument('--retriever', choices=['simple','merit'], default='merit')
    ap.add_argument('--captions-dir', type=Path, help='per-video captions; defaults to repaired captions if present')
    ap.add_argument('--questions', type=Path, help='normalized CG-Bench QA JSONL: retain exactly these UIDs and splits')
    ap.add_argument('--frames-per-clip', type=int, default=6, help='simple retrieval JPEG count')
    ap.add_argument('--frame-sampler', choices=['uniform', 'mdf'], default='uniform')
    ap.add_argument('--mdf-alpha', type=float, default=2.5)
    ap.add_argument('--mdf-batch-size', type=int, default=32)
    ap.add_argument('--mdf-encoder', choices=['clip', 'qwen3-vl'], default='clip')
    ap.add_argument('--mdf-patch-embed', choices=['conv3d', 'linear'], default='conv3d',
                    help='Qwen patch projection backend; linear avoids the PyTorch 2.9 Conv3d regression')
    from utils.qwen_mdf_encoder import DEFAULT_MODEL
    ap.add_argument('--mdf-qwen-model', type=Path, default=DEFAULT_MODEL,
                    help='local Qwen3-VL safetensors checkpoint; only visual weights are loaded')
    ap.add_argument('--mdf-image-max-pixels', type=int, default=131072,
                    help='Qwen MDF image resize area budget; independent of solver preprocessing')
    ap.add_argument('--mdf-model-cache', type=Path, default=Path('/data2/ccchu/model_cache/mdf'))
    ap.add_argument('--retrieved', type=Path, help='reuse completed simple rankings without embedding')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--base-pool', type=Path,
                    help='reuse a constructed pool for --stage retrieve; defaults to OUT/evidence_pool.jsonl')
    ap.add_argument('--stage', choices=['pool','retrieve','all'], default='all')
    ap.add_argument('--llm-model', default='Qwen/Qwen3-8B')
    ap.add_argument('--embedding-model', default='Qwen/Qwen3-Embedding-4B')
    ap.add_argument('--embedding-backend', choices=['qwen-text', 'wemm'], default='qwen-text')
    ap.add_argument('--embedding-frames-per-clip', type=int, default=6)
    ap.add_argument('--embedding-image-max-pixels', type=int, default=131072)
    ap.add_argument('--embedding-device', default='cuda:0')
    ap.add_argument('--embedding-batch-size', type=int, default=4)
    ap.add_argument('--embedding-memory-limit-gb', type=float, default=45.0,
                    help='WeMM per-process CUDA budget in decimal GB, including a 1 GiB safety reserve')
    ap.add_argument('--embedding-max-length', type=int, default=8192)
    ap.add_argument('--llm-max-input-tokens', type=int, default=32768)
    ap.add_argument('--llm-max-new-tokens', type=int, default=1024)
    ap.add_argument('--attn-implementation', choices=['sdpa','flash_attention_2'], default='sdpa')
    ap.add_argument('--max-rounds','--max-round', type=int, default=3)
    ap.add_argument('--topk','--top-k', default=None, help='simple: K (default 8); merit: round schedule (default 4,4,4)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--test-ratio', type=float, default=0.2)
    ap.add_argument('--limit', type=int, help='first N questions; base pool includes their entire videos')
    ap.add_argument('--validate-only', action='store_true', help='check existing inputs and join without models or writes')
    return ap


def main():
    ap = parser()
    args = ap.parse_args()
    try:
        if args.frame_sampler == 'mdf' and (args.retriever != 'simple' or args.retrieved):
            raise ValueError('MDF currently requires simple retrieval without --retrieved')
        if not math.isfinite(args.mdf_alpha) or args.mdf_alpha <= 0 or args.mdf_batch_size < 1:
            raise ValueError('MDF alpha and batch size must be positive')
        if args.mdf_image_max_pixels < 1024:
            raise ValueError('Qwen MDF pixel budget must be at least 1024 (32 x 32)')
        if not math.isfinite(args.embedding_memory_limit_gb) or args.embedding_memory_limit_gb <= 1.1:
            raise ValueError('Embedding memory budget must be finite and exceed 1.1 GB')
        if args.embedding_backend == 'wemm' and args.retriever != 'simple':
            raise ValueError('WeMM frame+caption retrieval currently requires --retriever simple')
        if min(args.embedding_frames_per_clip, args.embedding_image_max_pixels) < 1:
            raise ValueError('Embedding frame count and pixel budget must be positive')
        args.topk = [int(k) for k in (args.topk or ('8' if args.retriever == 'simple' else '4,4,4')).split(',')]
        if args.retriever == 'simple':
            args.max_rounds = 1
        if len(args.topk) == 1:
            args.topk *= args.max_rounds
        if args.max_rounds < 1 or len(args.topk) != args.max_rounds or min(args.topk) < 1:
            raise ValueError('Provide one positive top-K per round (or one K to repeat)')
        if not 0 < args.test_ratio < 1 or any(getattr(args,k)<1 for k in (
                'workers','embedding_batch_size','embedding_max_length','llm_max_input_tokens','llm_max_new_tokens','frames_per_clip')):
            raise ValueError('Invalid split ratio or nonpositive size')
        if args.llm_max_new_tokens > 2048:
            raise ValueError('--llm-max-new-tokens must not exceed 2048')
        if args.retrieved and args.retriever != 'simple':
            raise ValueError('--retrieved is only supported by simple retrieval')
        retrieval_devices(args)
        if args.limit is not None and args.limit < 1:
            raise ValueError('--limit must be positive')
    except ValueError as exc:
        ap.error(str(exc))
    for name in ('data_dir','memory_dir','out'):
        setattr(args,name,getattr(args,name).expanduser().resolve())
    repaired = args.memory_dir/'caption_repair'/'captions_repaired'
    args.captions_dir = (args.captions_dir or (repaired if repaired.is_dir() else args.memory_dir/'captions')).expanduser().resolve()
    if args.out == args.memory_dir:
        ap.error('--out must be separate from the input memory directory')
    questions = load_dataset_questions(args)
    if args.limit:
        questions = questions[:args.limit]
    base_pool = (args.base_pool or args.out/'evidence_pool.jsonl').expanduser().resolve()
    if args.validate_only:
        print(f'Validating {args.retriever} JPEG artifacts...', flush=True)
        pool = (read_jsonl(base_pool) if args.stage == 'retrieve' else
                build_base_pool(args.memory_dir,{q['video_id'] for q in questions},args.retriever,args.captions_dir))
        validate_pool(pool, questions, args.retriever)
        print(json.dumps({'retriever':args.retriever,'questions':len(questions),'clips':len(pool),'max_evidence':sum(args.topk)}))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.out/'.construct.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage != 'retrieve':
            print(f'Building {args.retriever} pool from JPEGs and captions...', flush=True)
            pool = build_base_pool(args.memory_dir,{q['video_id'] for q in questions},args.retriever,args.captions_dir)
            pool_path = args.out/'evidence_pool.jsonl'
            if pool_path.exists() and digest(read_jsonl(pool_path)) != digest(pool):
                raise ValueError('Existing output pool differs; choose a new --out')
            prep._write_jsonl_atomic(pool,pool_path)
            prep._write_jsonl_atomic([{'clip_id':r['clip_id'],'caption':r['caption'],'status':'complete'} for r in pool],args.out/'clip_captions.jsonl')
            atomic_json(args.out/'pool_config.json', dict(version=VERSION, dataset=args.dataset,
                data_dir=str(args.data_dir), memory_dir=str(args.memory_dir),
                retriever=args.retriever, captions_dir=str(args.captions_dir), clips=len(pool),
                videos=len({r['video_id'] for r in pool}), pool_sha256=digest(pool),
                model_note='Reuses existing MERIT JPEGs and captions.'))
            print(f'Base pool: {len(pool)} clips',flush=True)
        else:
            pool = read_jsonl(base_pool)
            expose_shared_pool(args.out, base_pool, pool)
        print(f'Validating {len(pool)} pool clips for {len(questions)} selected questions...', flush=True)
        validate_pool(pool, questions, args.retriever)
        if args.stage != 'pool':
            if args.retrieved:
                if (args.out/'question_evidence.checkpoint.jsonl').exists() or (args.out/'all.jsonl').exists():
                    raise ValueError('Import requires a fresh output directory')
                import_simple_results(args,pool,questions)
            else:
                retrieve_questions(args,pool,questions)


if __name__ == '__main__':
    main()
