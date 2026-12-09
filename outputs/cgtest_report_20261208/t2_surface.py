"""Classify the frozen CPython namespaces, including private helpers and alias bindings."""
from functools import wraps
import _t2_dispatch
import errno
import fcntl
import operator
import os
import posix
import sys
from types import BuiltinFunctionType, FunctionType, ModuleType, SimpleNamespace


# The complement is explicit too. New callables require a decision at installation.
# Commands, environment strings, memfd labels and result constructors have no
# filesystem target. samestat compares already-returned stat structures.
OS_HELPERS = set("""GenericAlias Mapping MutableMapping PathLike _Environ _check_methods
_exists _get_exports_list _wrap_close get_exec_path getenv getenvb popen""".split())
POSIX_NON_TARGET = set("""
DirEntry __loader__ WCOREDUMP WEXITSTATUS WIFCONTINUED WIFEXITED
WIFSIGNALED WIFSTOPPED WSTOPSIG WTERMSIG _exit abort confstr cpu_count ctermid error
eventfd fork forkpty getcwd getcwdb getegid geteuid
getgid getgrouplist getgroups getloadavg getlogin getpgid getpgrp getpid getppid
getpriority getrandom getresgid getresuid getsid getuid initgroups kill killpg major
makedev memfd_create minor nice openpty pipe pipe2 putenv register_at_fork
sched_get_priority_max sched_get_priority_min sched_getaffinity sched_getparam
sched_getscheduler sched_param sched_rr_get_interval sched_setaffinity sched_setparam
sched_setscheduler sched_yield setegid seteuid setgid setgroups setpgid setpgrp
setpriority setregid setresgid setresuid setreuid setsid setuid stat_result
statvfs_result strerror sync sysconf system terminal_size times times_result umask
uname uname_result unsetenv urandom wait wait3 wait4 waitid_result waitpid
waitstatus_to_exitcode
""".split())

# Each slot is (positional index, keyword). The checked value replaces the
# original so a PathLike, __index__ object or iterator is consumed only once.
def slots(*groups):
    return {name: operands for names, operands in groups for name in names.split()}


POSIX = slots(
    ('access chdir chmod chown chroot execv execve fspath getxattr lchown listdir listxattr '
     'lstat mkdir mkfifo mknod open pathconf posix_spawn posix_spawnp readlink remove '
     'removexattr rmdir scandir setxattr stat statvfs truncate unlink utime', ((0, 'path'),)),
    ('close device_encoding dup eventfd_read eventfd_write fchdir fchmod fchown fdatasync '
     'fpathconf fstat fstatvfs fsync ftruncate get_blocking get_inheritable get_terminal_size '
     'isatty lockf lseek posix_fadvise posix_fallocate pread preadv pwrite pwritev read readv '
     'set_blocking set_inheritable tcgetpgrp tcsetpgrp ttyname write writev', ((0, 'fd'),)),
    ('copy_file_range link rename replace splice symlink', ((0, 'src'), (1, 'dst'))),
    ('dup2', ((0, 'fd'), (1, 'fd2'))),
    ('sendfile', ((0, 'out_fd'), (1, 'in_fd'))),
    ('closerange waitid', ()),
)
OS = dict(POSIX, **slots(
    ('fsencode fsdecode', ((0, 'filename'),)), ('_fspath', ((0, 'path'),)),
    ('makedirs removedirs', ((0, 'name'),)), ('renames', ((0, 'old'), (1, 'new'))),
    ('walk _walk fwalk', ((0, 'top'),)), ('_fwalk', ((0, 'topfd'), (1, 'toppath'))),
    ('execl execle execlp execlpe execvp execvpe _execvpe', ((0, 'file'),)),
    ('spawnl spawnle spawnlp spawnlpe spawnv spawnve spawnvp spawnvpe _spawnvef', ((1, 'file'),)),
    ('fdopen', ((0, 'fd'),)),
))
PATH = slots(
    ('exists isfile islink ismount lexists expanduser expandvars normpath abspath _get_sep',
     ((0, 'path'),)),
    ('getatime getctime getmtime getsize realpath', ((0, 'filename'),)),
    ('isdir normcase isabs', ((0, 's'),)),
    ('split splitext splitdrive basename dirname', ((0, 'p'),)),
    ('samefile', ((0, 'f1'), (1, 'f2'))), ('sameopenfile', ((0, 'fp1'), (1, 'fp2'))),
    ('relpath', ((0, 'path'), (1, 'start'))),
    ('join commonpath commonprefix _joinrealpath', ()),
)
OWNERS = ((os, OS), (posix, POSIX), (os.path, PATH))
FSPATH = os._fspath  # stdlib's purely lexical implementation
CWD = posix.getcwd


def bind_checked(fn, prepare):
    if isinstance(fn, BuiltinFunctionType) and fn.__self__ is posix:
        dispatch = _t2_dispatch.bind(fn, prepare)
        # Preserve the public name/doc without publishing an unchecked backend.
        @wraps(fn)
        def checked(*args, **kwargs):
            return dispatch(*args, **kwargs)
        del checked.__wrapped__
        signature = fn.__text_signature__
        if signature:
            checked.__text_signature__ = signature.replace('($module, /, ', '(').replace('($module, ', '(')
        return checked

    @wraps(fn)
    def checked(*args, **kwargs):
        args, kwargs = prepare(*args, **kwargs)
        return fn(*args, **kwargs)
    return checked


def fd_link(path):
    prefix = '/proc/self/fd/'
    number = path[len(prefix):].removeprefix('-') if type(path) is str and path.startswith(prefix) else ''
    if not number.isascii() or not number.isdecimal():
        raise PermissionError('Expected a procfs descriptor')
    return (path,), {}


def fd_directory():
    return ('/proc/self/fd',), {}


READLINK = bind_checked(posix.readlink, fd_link)
open_descriptors = bind_checked(posix.listdir, fd_directory)


# CPython join calls os.fspath on detached components. Check the assembled
# targets in checked_call, then let the stock algorithm convert the pieces
# without reinterpreting each basename as relative to the process cwd.
def lexical_parser(fn):
    # These pinned stdlib functions use os only to spell their arguments.
    namespace = {k: fn.__globals__[k] for k in (*fn.__code__.co_names, '__builtins__', '__name__')
                 if k in fn.__globals__}
    namespace['os'] = SimpleNamespace(fspath=FSPATH)
    return FunctionType(fn.__code__, namespace,
                        fn.__name__, fn.__defaults__, fn.__closure__)


NATIVE_JOIN = os.path.join
JOIN_PARTS = lexical_parser(NATIVE_JOIN)


def inventory():
    result = {}
    excluded = {posix: POSIX_NON_TARGET, os: POSIX_NON_TARGET | OS_HELPERS, os.path: {'samestat'}}
    for module, specs in OWNERS:
        live = {name for name in dir(module) if callable(getattr(module, name))}
        unknown = live - specs.keys() - excluded[module]
        missing = specs.keys() - live
        if unknown or missing:
            raise RuntimeError(f'{module.__name__} callable drift: unknown={unknown}, missing={missing}')
        result[module] = sorted(specs)
    return result


def install_bindings(bindings, make_wrapper):
    # os and posix export many of the same objects. Keep one replacement per
    # identity so capability tests and pre-imported aliases agree.
    replacements = {}
    for module, specs in OWNERS:
        for name in bindings[module]:
            old = getattr(module, name)
            if id(old) not in replacements:
                replacements[id(old)] = old, make_wrapper(module, name, old, specs)
            setattr(module, name, replacements[id(old)][1])

    for key, supported in vars(os).items():
        if key.startswith('supports_') and isinstance(supported, set):
            for old in tuple(supported):
                if id(old) in replacements:
                    supported.remove(old)
                    supported.add(replacements[id(old)][1])

    def patch_defaults(fn):
        for attr in ('__defaults__', '__kwdefaults__'):
            defaults = getattr(fn, attr)
            if isinstance(defaults, tuple) and any(id(v) in replacements for v in defaults):
                fn.__defaults__ = tuple(replacements[id(v)][1] if id(v) in replacements else v
                                        for v in defaults)
            elif isinstance(defaults, dict):
                for key, value in defaults.items():
                    if id(value) in replacements:
                        defaults[key] = replacements[id(value)][1]

    def patch_class(cls):
        for name, value in tuple(vars(cls).items()):
            raw = value.__func__ if isinstance(value, (classmethod, staticmethod)) else value
            if id(raw) in replacements:
                # Native module functions cached on a class do not bind self.
                setattr(cls, name, staticmethod(replacements[id(raw)][1]))
            elif isinstance(raw, FunctionType):
                patch_defaults(raw)

    for module in tuple(sys.modules.values()):
        if not isinstance(module, ModuleType):
            continue
        namespace = vars(module)
        modname = namespace.get('__name__', '')
        stdlib = modname.partition('.')[0] in sys.stdlib_module_names
        for name, value in tuple(namespace.items()):
            pair = replacements.get(id(value))
            if pair and (stdlib or isinstance(value, BuiltinFunctionType)):
                namespace[name] = pair[1]
            elif stdlib and isinstance(value, FunctionType) and value.__module__ == modname:
                patch_defaults(value)
            elif stdlib and type(value) is type and value.__module__ == modname:
                patch_class(value)


def coerce(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        value = FSPATH(value)
        # The native path converter consumes the underlying string contents.
        if isinstance(value, str):
            return str.__str__(value)
        return value if type(value) is bytes else memoryview(value).tobytes()
    return operator.index(value)


def decode(value):
    return value.decode(sys.getfilesystemencoding(), sys.getfilesystemencodeerrors()) if isinstance(value, bytes) else value


def join(base, child):
    if child.startswith('/'):
        return child
    return base + ('' if base.endswith('/') or not base else '/') + child


def fd_path(fd):
    try:
        return READLINK('/proc/self/fd/' + str(fd)).removesuffix(' (deleted)')
    except FileNotFoundError:
        # A dup2 destination may be unused. F_GETFD checks the descriptor
        # table without querying the file. A live but unresolvable fd is denied.
        try:
            fcntl.fcntl(fd, fcntl.F_GETFD)
        except (ValueError, OverflowError):
            return None
        except OSError as exc:
            if exc.errno == errno.EBADF:
                return None
            raise
        raise PermissionError(f'Cannot resolve live descriptor {fd}') from None


def absolute(value, directory=None):
    if isinstance(value, int):
        path = fd_path(value)
        return path if path and path.startswith('/') else None
    path = '.' if value is None else decode(value)
    if path.startswith('/'):
        return path
    if directory in (None, -100):
        return join(CWD(), path)
    base = fd_path(directory)
    if base is None:
        raise OSError(errno.EBADF, 'Bad directory file descriptor')
    if not base.startswith('/'):
        raise NotADirectoryError(errno.ENOTDIR, 'Descriptor has no directory path')
    return join(base, path)


SEARCH_PATH = {'execlp', 'execlpe', 'execvp', 'execvpe', '_execvpe', 'spawnlp', 'spawnlpe',
               'spawnvp', 'spawnvpe', 'posix_spawnp'}


# Argument Clinic uses PyObject_AsFileDescriptor for these frozen bindings.
FILE_OBJECT_FDS = {'eventfd_read', 'eventfd_write', 'fchdir', 'fdatasync', 'fpathconf', 'fsync'}


def checked_call(fn, name, specs, check):
    """check(value, directory) is supplied independently by guard and observer."""
    if fn is NATIVE_JOIN:
        fn = JOIN_PARTS

    def prepare(*args, **kwargs):
        argv = list(args)

        def operand(index, key, default=None):
            return argv[index] if index < len(argv) else kwargs.get(key, default)

        def store(index, key, value):
            if index < len(argv):
                argv[index] = value
            elif key in kwargs:
                kwargs[key] = value

        def target(value, directory=None):
            value = None if value is None else coerce(value)
            check(value, directory)
            return value

        for key in ('dir_fd', 'src_dir_fd', 'dst_dir_fd'):
            if kwargs.get(key) is not None:
                descriptor = kwargs[key] = operator.index(kwargs[key])
                if descriptor != -100:
                    check(descriptor, None)

        for index, key in specs[name]:
            default = 1 if name == 'get_terminal_size' else None
            value = operand(index, key, default)
            directory = kwargs.get(key + '_dir_fd', kwargs.get('dir_fd'))
            if name == 'symlink' and key == 'src' and value is not None:
                # Relative symlink contents are interpreted at the link's parent.
                value = coerce(value)
                dst = operand(1, 'dst')
                if dst is not None:
                    dst = coerce(dst)
                    store(1, 'dst', dst)
                    base = absolute(dst, directory)
                    if base:
                        check(join(base.rpartition('/')[0] or '/', decode(value)), None)
            else:
                if (key == 'fd' and name in FILE_OBJECT_FDS and not isinstance(value, int)
                        and hasattr(value, 'fileno')):
                    value = operator.index(value.fileno())
                value = target(value, directory)
            store(index, key, value)

        if name in SEARCH_PATH:
            index, key = specs[name][0]
            executable = decode(operand(index, key))
            if '/' not in executable:
                env = None
                if name in ('execlpe', 'spawnlpe'):
                    env = argv[-1]
                elif name in ('execvpe', '_execvpe', 'spawnvpe'):
                    env = operand(index + 2, 'env')
                # libc spawnp uses the parent's PATH even with a supplied env.
                for directory in os.get_exec_path(env):
                    check(join(directory, executable), None)

        if name == 'closerange':
            low, high = map(operator.index, argv[:2])
            for item in open_descriptors():
                descriptor = int(item)
                if low <= descriptor < high:
                    check(descriptor, None)
            argv[:2] = low, high
        elif name == 'waitid':
            kind = operator.index(operand(0, 'idtype'))
            store(0, 'idtype', kind)
            if kind == posix.P_PIDFD:
                store(1, 'id', target(operand(1, 'id')))
        elif name in ('commonprefix', 'commonpath'):
            key = 'm' if name == 'commonprefix' else 'paths'
            items = tuple(operand(0, key))
            if name == 'commonpath' or not items or not isinstance(items[0], (tuple, list)):
                items = tuple(target(item) for item in items)
            store(0, key, items)
        elif name in ('join', '_joinrealpath'):
            # Validate each progressively assembled path in its actual base.
            keys = ('path', 'rest') if name == '_joinrealpath' else ('a',) + ('p',) * max(0, len(argv)-1)
            path = ''
            for i, key in enumerate(keys):
                value = coerce(operand(i, key))
                store(i, key, value)
                path = join(path, decode(value))
                check(path, None)
        elif name in ('posix_spawn', 'posix_spawnp') and kwargs.get('file_actions') is not None:
            actions = []
            for action in kwargs['file_actions']:
                kind, *fields = action
                kind = operator.index(kind)
                fields[0] = target(fields[0])
                if kind in (posix.POSIX_SPAWN_OPEN, posix.POSIX_SPAWN_DUP2):
                    fields[1] = target(fields[1])
                actions.append((kind, *fields))
            kwargs['file_actions'] = actions
        return tuple(argv), kwargs

    dispatch = bind_checked(fn, prepare)
    if name not in ('expandvars', 'expanduser'):
        return dispatch

    @wraps(dispatch)
    def expanded(*args, **kwargs):
        result = dispatch(*args, **kwargs)
        check(result, None)
        return result
    return expanded
