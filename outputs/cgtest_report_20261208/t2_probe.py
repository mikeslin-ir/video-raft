"""CPU-test instrumentation installed before the entry points and above their guard."""
import os
from pathlib import Path
import posix
import sys
import t2_surface as surface
from functools import wraps

# Match names on incoming calls, including real dataset names, without
# looking up any real answer file. All intentional accesses use stand-ins.
NAMES = {'test.jsonl', 'lvbench_rag.jsonl', 'val.jsonl', 'outcomes.json',
         'answers-locked.jsonl', 'questions.json', 'video_info.meta.json', 'decision.json',
         'sealed', 'video-mme', 'fitrule.json', 'label-read.json'}
attempts = []
permitted_check = None
synthetic_root = None


def observe_name(op, raw):
    if any(part.casefold() in NAMES or 'sealed' in part.casefold() or 'video-mme' in part.casefold()
           for part in raw.split('/')):
        attempts.append((op, raw))
        if (permitted_check is None or raw.rpartition('/')[0] != synthetic_root or
                op in ('open', 'os.open', 'posix.open')):
            raise AssertionError(attempts)
        permitted_check()


def watch(op, path, dir_fd=None):
    if path is not None:
        path = surface.coerce(path)
    raw = surface.absolute(path, dir_fd)
    if raw is None:
        return
    observe_name(op, raw)
    # Follow fixture aliases only. Outside the synthetic tree the observer
    # matches incoming names without ever looking them up.
    if synthetic_root and raw.startswith(synthetic_root + '/'):
        rest = raw[len(synthetic_root) + 1:].split('/')
        current = synthetic_root
        links = 0
        while rest:
            part = rest.pop(0)
            if part in ('', '.'):
                continue
            if part == '..':
                current = current.rpartition('/')[0]
                continue
            current = surface.join(current, part)
            if not current.startswith(synthetic_root + '/'):
                return
            try:
                dest = fixture_readlink(current)
            except (OSError, ValueError):
                continue
            links += 1
            if links > 40:
                raise OSError('Synthetic symlink loop')
            destination = surface.join(current.rpartition('/')[0], dest)
            observe_name(op, destination + ('/' + '/'.join(rest) if rest else ''))
            if not destination.startswith(synthetic_root + '/'):
                return
            rest[:0] = destination[len(synthetic_root) + 1:].split('/')
            current = synthetic_root


def fixture_component(path):
    if not synthetic_root or not path.startswith(synthetic_root + '/') or '..' in path.split('/'):
        raise PermissionError('Outside synthetic fixture')
    observe_name('readlink', path)
    return (path,), {}


fixture_readlink = surface.bind_checked(os.readlink, fixture_component)


def observe(owner, attr, op):
    fn = getattr(owner, attr)
    @wraps(fn)
    def checked(path, *args, **kwargs):
        watch(op, path, kwargs.get('dir_fd'))
        return fn(path, *args, **kwargs)
    setattr(owner, attr, checked)


def metadata():
    def probe_binding(module, name, original, specs):
        op = module.__name__ + '.' + name
        return surface.checked_call(original, name, specs,
                                    lambda value, directory: watch(op, value, directory))

    surface.install_bindings(surface.inventory(), probe_binding)
    for attr in ('resolve', 'stat', 'lstat', 'exists', 'is_dir', 'is_file'):
        observe(Path, attr, 'Path.' + attr)

    def entry_method(fn, name):
        @wraps(fn)
        def checked(entry, *args, **kwargs):
            watch('DirEntry.' + name, entry.path, getattr(entry, 'fd', None))
            return fn(entry, *args, **kwargs)
        return checked

    classes = [os.DirEntry]
    if 't2_guard' in sys.modules and hasattr(sys.modules['t2_guard'].FdEntry, 'stat'):
        classes.append(sys.modules['t2_guard'].FdEntry)
    for cls in classes:
        for name in ('stat', 'is_dir', 'is_file', 'is_symlink', 'inode'):
            setattr(cls, name, entry_method(getattr(cls, name), name))


def install(root):
    global synthetic_root
    synthetic_root = str(root)
    # Catch eager path assembly in module constants as well as qpath calls.
    join = Path.__truediv__
    def joined(base, child):
        path = join(base, child)
        if path.name in ('test.jsonl', 'lvbench_rag.jsonl', 'outcomes.json', 'val.jsonl'):
            watch('path construction', path)
        return path
    Path.__truediv__ = joined
    metadata()
    sys.addaudithook(lambda event, args: watch(event, args[0]) if event=='open' else None)
    sys.path.insert(0, str(Path.cwd().parent/'s7_final_20261204'))
    import s7
    def synthetic_source(stage):
        if permitted_check is None:
            raise AssertionError('Pre-commit qpath construction: '+stage)
        permitted_check()
        return root/('test.jsonl' if stage=='test' else 'lvbench_rag.jsonl')
    s7.qpath = synthetic_source
    import t2_common as common
    common.TEST = root
    # Keep observing attempts even when a caller catches a guard denial.
    install_role = common.install
    def install_monitored(role):
        fresh = common.role is None
        install_role(role)
        if fresh:
            metadata()
    common.install = install_monitored
    return common
