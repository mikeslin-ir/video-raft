"""Guard Python file and metadata calls, including cached CPython pathlib/DirEntry routes."""
from collections import deque
from contextvars import ContextVar
import errno
from functools import wraps
import t2_surface as surface
import operator
import os
import pathlib
import posix
import sys
from urllib.parse import unquote, urlsplit


class FdEntry:
    def __init__(self, entry, fd):
        self.entry, self.fd = entry, fd
        self.name, self.path = entry.name, entry.path

    def __fspath__(self):
        return self.path


def install_hooks(check_component, allow_open):
    bindings = surface.inventory()
    def checked_component(path, opening):
        check_component(path, opening)
        return (path,), {}

    readlink = surface.bind_checked(os.readlink, checked_component)
    origin = ContextVar('t2_open_origin', default=None)

    def check(path, dir_fd=None, opening=False):
        raw = surface.absolute(path, dir_fd)
        if raw is None:  # pipes and sockets
            return None, None
        # Inspect names before readlink, including components traversed before
        # "..". Never resolve or retrieve the inode of a denied component.
        normalized = []
        for part in raw.split('/'):
            if part == '..':
                if normalized:
                    normalized.pop()
            elif part not in ('', '.'):
                normalized.append(part)
        lexical = '/' + '/'.join(normalized)
        check_component(lexical, opening)
        if '\0' in raw:
            # Non-filesystem strings also occur in purely lexical predicates.
            return lexical, lexical
        parts = deque(raw.split('/'))
        current = '/'
        links = 0
        while parts:
            part = parts.popleft()
            if part in ('', '.'):
                continue
            if part == '..':
                current = current.rpartition('/')[0] or '/'
                continue
            current = surface.join(current, part)
            try:
                link = readlink(current, opening)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG):
                    raise
            else:
                if current.startswith('/proc/') and link.endswith(' (deleted)'):
                    check_component(link.removesuffix(' (deleted)'), opening)
                links += 1
                if links > 40:
                    raise OSError(errno.ELOOP, 'Too many symbolic links', raw)
                current = '/' if link.startswith('/') else current.rpartition('/')[0] or '/'
                parts.extendleft(reversed(link.split('/')))
        return lexical, current

    def entry_method(fn):
        @wraps(fn)
        def checked(entry, *args, **kwargs):
            if isinstance(entry, FdEntry):
                check(entry.name, entry.fd)
                entry = entry.entry
            elif entry.path == entry.name:
                # A native entry from an fd scan retained before installation.
                raise PermissionError('Unverifiable DirEntry directory fd')
            else:
                check(entry.path)
            return fn(entry, *args, **kwargs)
        return checked

    for attr in ('stat', 'is_dir', 'is_file', 'is_symlink', 'inode'):
        method = entry_method(getattr(os.DirEntry, attr))
        setattr(os.DirEntry, attr, method)
        setattr(FdEntry, attr, method)

    class FdScan:
        def __init__(self, entries, fd):
            self.entries, self.fd = entries, fd

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def close(self):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            return FdEntry(next(self.entries), self.fd)

    def guard_binding(module, name, original, specs):
        checked = surface.checked_call(original, name, specs, check)
        if module in (os, posix) and name == 'scandir':
            @wraps(checked)
            def scan(path=None):
                path = surface.coerce(path) if path is not None else None
                entries = checked(path)
                return FdScan(entries, path) if isinstance(path, int) else entries
            return scan
        if module in (os, posix) and name == 'open':
            @wraps(checked)
            def open_at(path, *args, dir_fd=None, **kwargs):
                path = surface.coerce(path)
                if dir_fd is not None:
                    dir_fd = operator.index(dir_fd)
                token = origin.set((path, dir_fd))
                try:
                    return checked(path, *args, dir_fd=dir_fd, **kwargs)
                finally:
                    origin.reset(token)
            return open_at
        return checked

    surface.install_bindings(bindings, guard_binding)

    # PurePath assembles strings (including detached basenames in A3) without
    # addressing the filesystem. Keep this parser purely lexical after public
    # os.fspath becomes a guarded operation. All accessors still use the guard.
    parser = pathlib.PurePath._parse_args.__func__
    pathlib.PurePath._parse_args = classmethod(surface.lexical_parser(parser))
    accessor = getattr(pathlib, '_NormalAccessor', None)
    if accessor is not None:
        for attr in vars(accessor).copy():
            if attr in surface.OS and attr != 'open':
                setattr(accessor, attr, staticmethod(getattr(os, attr)))
            elif attr in surface.PATH:
                setattr(accessor, attr, staticmethod(getattr(os.path, attr)))

    def audit(event, args):
        if event not in ('open', 'sqlite3.connect'):
            return
        raw, fd = args[0], None
        if event == 'sqlite3.connect':
            raw = surface.decode(surface.FSPATH(raw))
            if raw.startswith('file:'):
                raw = unquote(urlsplit(raw).path)
        if event == 'open' and args[1] is None and not isinstance(raw, int) and not surface.decode(raw).startswith('/'):
            info = origin.get()
            if not info or info[0] is not raw:
                raise PermissionError('Unverifiable openat')
            fd = info[1]
        lexical, real = check(raw, fd, opening=True)
        if lexical is not None:
            write = event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT)
            allow_open(lexical, write)
            if lexical != real:
                allow_open(real, write)

    sys.addaudithook(audit)
