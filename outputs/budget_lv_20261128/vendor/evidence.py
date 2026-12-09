import hashlib
import json
from types import SimpleNamespace


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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


def simple_clip_text(clip):
    return f"Video clip evidence.\nTimestamp: {clip['timestamp']}\nVisual caption: {clip['caption']}"


def simple_query_text(row):
    options = '\n'.join(f'({k}) {v}' for k, v in row['options'].items())
    return f"Instruct: {prep.DEFAULT_RETRIEVAL_INSTRUCTION}\nQuery: {row['question']}\n{options}"


def simple_text_fingerprint(model, max_length, texts):
    return digest(['simple', model, max_length, texts])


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


def evenly(items, n):
    """Sample ordered items at endpoint-inclusive ranks round(i*(N-1)/(n-1))."""
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[(len(items)-1)//2]]
    return [items[round(i*(len(items)-1)/(n-1))] for i in range(n)]


def distance(t, intervals):
    return min(max(a-t, 0, t-b) for a, b in intervals)

from vendor import retrieval_text as prep
