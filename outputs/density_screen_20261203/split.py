"""Only decode a question after authorizing its leading (uid,video_id) fields."""
import hashlib
import json
import mmap
import re
from collections import Counter
from shared import ART, SPLIT, atomic, cpu_only, object_hash, read, require, save, sha

HEADER = re.compile(rb'\{"uid": "([^"\\]+)", "video_id": "([^"\\]+)",')

def indexed(path, allowed=None):
    """Skip sealed JSONL bodies by offset. IDs are the only data projected for the census."""
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        while start < len(data):
            header = HEADER.match(data, start)
            require(header, f'Invalid identity prefix at {path}/{start}')
            uid, video = [x.decode() for x in header.groups()]
            end = data.find(b'\n', header.end())
            if end < 0:
                end = len(data)
            if allowed is None:
                yield uid, video
            elif video in allowed:
                row = json.loads(data[start:end])
                require((uid, video) == (row['uid'], row['video_id']), 'Identity drift')
                yield row
            start = end + 1

def locked_json(path, value):
    if path.exists():
        require(read(path) == value, f'Frozen file differs: {path}')
    else:
        save(path, value)

def freeze_split():
    published = read(SPLIT/'splits.json')['video_to_split']
    def digest(video):
        return hashlib.sha256(('density42/'+video).encode()).hexdigest()
    videos = sorted((v for v,s in published.items() if s == 'val'), key=digest)
    counts = Counter(v for _,v in indexed(SPLIT/'val.jsonl'))
    require(set(videos) == set(counts), 'Validation videos differ')
    result = {'order': 'ascending SHA256(UTF-8 density42/ + video_id); zero-based'}
    for name, group, expected in [('screen', videos[::2], (60,231)), ('holdout', videos[1::2], (59,230))]:
        n = sum(counts[v] for v in group)
        require((len(group), n) == expected, f'{name} census')
        result[name] = dict(videos=group, questions=n, ordered_videos_sha256=object_hash(group))
    result['video_sha256'] = {v:digest(v) for v in videos}
    locked_json(ART/'split.json', result)
    stamp = ART/'split.json.sha256'
    value = sha(ART/'split.json')+'  split.json\n'
    if stamp.exists():
        require(stamp.read_text() == value, 'Split digest drift')
    else:
        atomic(stamp, value)
    return result

if __name__ == '__main__':
    cpu_only()
    print({k:(len(v['videos']),v['questions']) for k,v in freeze_split().items() if k in ('screen','holdout')})
