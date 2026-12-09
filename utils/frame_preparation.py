"""Extract resumable MERIT-compatible JPEG windows for CG-Bench and LVBench."""
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from utils.retrieval import _write_jsonl_atomic


def _stamp(seconds, compact=False):
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return (f'{hours:02d}{minutes:02d}{seconds:02d}' if compact else
            f'{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}')


def _atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def _valid_jpeg(path):
    from PIL import Image
    try:
        with Image.open(path) as image:
            image.load()
            return image.format == 'JPEG'
    except (OSError, ValueError):
        return False


def extract_video(source, output, overwrite=False):
    """Preserve prior extraction settings, markers and decoder retry behavior."""
    probe = json.loads(subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=start_time,duration:format=start_time,duration', '-of', 'json', str(source)
    ], check=True, capture_output=True, text=True).stdout)
    container_duration = float(probe['format']['duration'])
    stream = (probe.get('streams') or [{}])[0]
    video_end = container_duration
    if stream.get('duration') not in (None, 'N/A'):
        video_end = (float(stream['duration']) + float(stream.get('start_time', '0'))
                     - float(probe['format'].get('start_time', '0')))
    if any(not math.isfinite(v) or v <= 0 for v in (container_duration, video_end)):
        raise ValueError(f'Invalid duration: {source}')
    stop = min(int(container_duration), math.ceil(video_end))
    duration = min(container_duration, video_end)
    stat = source.stat()
    settings = dict(source_video=str(source), source_size=stat.st_size,
                    source_mtime_ns=stat.st_mtime_ns, clip_len=30, sampling_fps=1.0,
                    jpeg_quality=2, duration_basis='container')
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output/'.extraction.json'
    marker = output/'.complete.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings and not overwrite:
            raise ValueError(f'Source/settings changed for {source}; use --overwrite-frames')
    elif any(output.glob('*/*.jpg')) and not overwrite:
        raise ValueError(f'Untracked frames in {output}; use --overwrite-frames')
    marker.unlink(missing_ok=True)
    if overwrite:
        for frame in output.glob(f'{source.stem}_*/*.jpg'):
            frame.unlink()
        for folder in output.glob(f'{source.stem}_*'):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    _atomic_json(settings_path, settings)
    rows = []
    for index, start in enumerate(range(0, stop, 30)):
        folder = output/f'{source.stem}_{_stamp(start, True)}'
        folder.mkdir(exist_ok=True)
        timestamps = list(range(start, min(start+30, stop)))
        for second in timestamps:
            frame = folder/f'{source.stem}_{_stamp(second, True)}.jpg'
            if _valid_jpeg(frame):
                continue
            temporary = frame.with_suffix('.tmp.jpg')
            attempts = [('direct', ['-ss', str(second), '-i', str(source)]),
                        ('preroll', ['-ss', str(max(0, second-30)), '-i', str(source),
                                     '-ss', str(min(second, 30))]),
                        ('from_start', ['-i', str(source), '-ss', str(second)])]
            try:
                for method, seek in attempts:
                    temporary.unlink(missing_ok=True)
                    decoded = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error',
                        '-y', *seek, '-frames:v', '1', '-q:v', '2', str(temporary)],
                        capture_output=True, text=True)
                    valid = _valid_jpeg(temporary)
                    clean = decoded.returncode == 0 and valid and not decoded.stderr.strip()
                    if method != 'direct' or not clean:
                        with (output/'.decode_errors.jsonl').open('a') as log:
                            log.write(json.dumps(dict(video_id=source.stem, second=second,
                                method=method, returncode=decoded.returncode, valid_jpeg=valid,
                                accepted=clean, stderr=decoded.stderr))+'\n')
                    if clean:
                        temporary.replace(frame)
                        break
                else:
                    raise RuntimeError(f'Failed to extract clean JPEG: {source} at {second}s')
            finally:
                temporary.unlink(missing_ok=True)
        end = min(start+30, duration)
        rows.append(dict(schema_version=2, media_type='frames',
            clip_id=f'{source.stem}_clip_{index:05d}', video_id=source.stem, clip_index=index,
            source_video=str(source), source_duration=duration, start_time=float(start),
            end_time=end, duration=end-start, timestamp=f'{_stamp(start)}-{_stamp(end)}',
            frame_path=str(folder), frame_count=len(timestamps), sampling_fps=1.0,
            frame_timestamps=timestamps, caption=None))
    _atomic_json(marker, dict(settings, duration=duration, container_duration=container_duration,
        video_end=video_end, sampling_stop=stop, window_count=len(rows),
        frame_count=sum(r['frame_count'] for r in rows)))
    return rows


def extract_dataset(args):
    import fcntl
    data = args.data_dir.expanduser().resolve()
    if args.dataset == 'cgbench':
        records = json.loads((data/'cgbench.json').read_text())
        ids = [r['video_uid'] for r in records]
        videos = data/'cg_videos_720p'
    else:
        ids = [json.loads(line)['key'] for line in
               (data/'video_info.meta.jsonl').read_text().splitlines() if line.strip()]
        videos = data/'all_videos'
    if not ids:
        raise ValueError('Dataset contains no videos')
    sources = []
    for video_id in dict.fromkeys(ids):
        if (not isinstance(video_id, str) or not video_id.strip() or
                video_id in ('.', '..') or '/' in video_id or '\\' in video_id):
            raise ValueError(f'Invalid video ID: {video_id!r}')
        matches = [videos/f'{video_id}{ext}' for ext in ('.mp4','.mkv','.webm','.mov','.avi')
                   if (videos/f'{video_id}{ext}').is_file()]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one source video for {video_id}, found {matches}')
        sources.append(matches[0])
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.extraction.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def extract(source):
            print(f'Extracting MERIT frames for {source.stem}...', flush=True)
            return extract_video(source, output/'frames'/source.stem, args.overwrite_frames)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(extract, sources))
        rows = [row for video in results for row in video]
        _write_jsonl_atomic(rows, output/'evidence_pool.jsonl')
    print(json.dumps(dict(videos=len(sources), clips=len(rows),
                         frames=sum(r['frame_count'] for r in rows))))
    return 0
