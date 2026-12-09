"""Study-specific inputs for Gate 0's scheduler and scored worker."""
from functools import lru_cache
from design import DATA, JOBS, jsonlines
from study import HERE, PARENT, digest, read

CARDS = {'2': 'GPU-e69a76c6-8cdb-428a-1101-c451cea6838a',
         '3': 'GPU-d985e973-e83c-b9e7-955d-f83baa8ec59a'}
SMOKE = None  # the shared queue module also exposes a Gate 0-specific CLI


def pair_for(job):
    return job, DATA[job]


@lru_cache(None)
def requests(job):
    if job not in JOBS:
        raise ValueError(job)
    return jsonlines(HERE/'requests'/f'{job}.jsonl')


@lru_cache(None)
def frozen():
    meta = read(HERE/'prepared.json')
    for p, sha in meta['sha256'].items():
        if digest(HERE/p) != sha:
            raise ValueError(f'Frozen dependency changed: {p}')
    return meta


@lru_cache(None)
def job_config(pair):
    job, data = pair
    if pair != pair_for(job):
        raise ValueError(pair)
    frozen()
    base = read(PARENT/'runs'/'B1'/data/'run_config.json')
    for key in ('admission','cuda_visible_devices','gpu_uuid','runtime'):
        base.pop(key)
    return dict(base, variant=job, score_letters=True, prepared_sha256=digest(HERE/'prepared.json'),
                request_file=str(HERE/'requests'/f'{job}.jsonl'),
                request_sha256=frozen()['sha256'][f'requests/{job}.jsonl'])
