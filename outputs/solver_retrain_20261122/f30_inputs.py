"""The frame-density study's selector and settings, imported via read-only links."""
import study  # Bind frame_inputs to this study's prompt builder and runtime directories.
from frame_inputs import VARIANTS, select_frames

F30_NAMES = tuple(name + '-F30' for name in study.ADAPTERS)


def displayed(evidence):
    return [dict(clip, frame_paths=select_frames(clip, VARIANTS['F30']['frames_per_clip']))
            for clip in evidence]


def eval_config(name, dataset):
    blind = name.endswith('-NE')
    adapter = name.removesuffix('-NE')
    if adapter not in (*F30_NAMES, 'original-F30'):
        return study.config(name, dataset)
    base = study.config(adapter.split('-')[0], dataset)
    spec = VARIANTS['F30']
    base.update(spec, variant=name, no_evidence=blind,
                max_model_len=spec['max_input_tokens'] + base['max_new_tokens'],
                limit_mm_per_prompt={'image': 0 if blind else 8 * spec['frames_per_clip'], 'video': 0},
                mm_processor_kwargs=dict(base['mm_processor_kwargs'], max_pixels=spec['image_max_pixels']),
                supplement_ne_from='D2' if dataset == 'D4-LV' else None)
    if adapter in F30_NAMES:
        base['adapter'] = str(study.HERE/'checkpoints'/adapter/'adapter')
    return base


def build(row, config):
    if config.get('frames_per_clip') == 30 and not config.get('no_evidence'):
        row = dict(row, evidence=displayed(row['evidence']))
    return study.build(row, config)
