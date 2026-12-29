"""Runs one snippet in a separate child process with a few brakes on.

Started by ``analyzer.views.execute_code`` as::

    python -I -B snippet_runner.py <workdir> <dataset-file-or-empty>

``user_code.py`` and ``policy.json`` are read from ``<workdir>``. Nothing is
imported from Django here and this file is never imported as a module: it only
runs as a script, in isolated mode (``-I``), so neither the project folder nor
``PYTHONPATH`` is on ``sys.path``.

Be clear about what this is. The snippet runs as the same operating-system user
as the app, with that user's permissions. The checks below are brakes against
mistakes: an import outside the list, a socket, a new process, a write into the
wrong folder. They are not a boundary. Code that tries to get around them can,
and the tests include the attempt that beat the first version of this file. The
README says the same, and it is why the feature is off unless the user turns it
on and why the only code worth running here is code the user has read.

Order of work, and why:

1. set resource limits (POSIX only),
2. change into the temp folder,
3. import the modules the snippet asks for, and load the dataset copy,
4. install the audit hook,
5. run the snippet with a restricted builtins table.

Step 3 comes before step 4 on purpose. A library's own import machinery pulls in
``unittest``, ``tempfile``, ``atexit`` and friends, and that is the library
talking, not the snippet. Loading the snippet's libraries first means those
imports are done before any check exists, and the import list only ever applies
to the snippet's own code, through the ``__import__`` it is given.

The hook keeps its state in default arguments, never in module globals. An
earlier version read its lists from module globals, and a snippet reached this
module through ``pd.io.common.os.path.sys``, emptied those globals and then ran
a shell command. That escape is a regression test now.
"""

import builtins
import json
import os
import sys
import traceback

MAX_ERROR_LINES = 8


# --------------------------------------------------------------------------
# Resource limits (Linux / macOS; Windows has no equivalent in the stdlib)
# --------------------------------------------------------------------------
def _set_limits(timeout):
    try:
        import resource
    except ImportError:
        return

    limits = [
        ('RLIMIT_CPU', int(timeout) + 2),          # seconds of CPU
        ('RLIMIT_FSIZE', 50 * 1024 * 1024),        # 50 MB of files written
        ('RLIMIT_AS', 2 * 1024 ** 3),              # 2 GB of memory
        ('RLIMIT_CORE', 0),                        # no core dumps
        ('RLIMIT_NOFILE', 256),                    # no fd exhaustion
    ]
    for name, value in limits:
        try:
            limit = getattr(resource, name)
        except AttributeError:
            continue
        try:
            _soft, hard = resource.getrlimit(limit)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(limit, (value, hard))
        except (ValueError, OSError):
            continue


# --------------------------------------------------------------------------
# Loading the snippet's libraries before any check exists
# --------------------------------------------------------------------------
def preload(modules):
    """Import the modules the snippet named. Failures are left alone: the
    snippet gets the normal ImportError when it runs.

    Library notices raised while loading (threadpoolctl reporting the OpenMP
    runtimes it found, joblib, matplotlib's font cache) are recorded and
    dropped. They are not the snippet's business and they are not an error.
    """
    import warnings
    if any(str(name).split('.')[0] == 'matplotlib' for name in modules):
        os.environ.setdefault('MPLBACKEND', 'Agg')   # before matplotlib loads
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name in modules:
            try:
                __import__(name)
            except Exception:                        # noqa: BLE001
                continue
        # joblib looks for the number of physical cores by starting lscpu (or
        # powershell on Windows). Do that here, once, so the answer is cached
        # and the probe never meets the brake later and warns about it.
        try:
            from joblib.externals.loky.backend import context as _loky
            _loky._count_physical_cores()
        except Exception:                            # noqa: BLE001
            pass

        # KMeans, PCA and friends build this lazily and it needs ctypes.
        if 'sklearn' in sys.modules:
            try:
                from sklearn.utils.parallel import _get_threadpool_controller
                _get_threadpool_controller()
            except Exception:                        # noqa: BLE001
                pass


# --------------------------------------------------------------------------
# The brakes
# --------------------------------------------------------------------------
# Events refused outright, wherever they come from.
_BLOCKED_EVENTS = (
    # network
    'socket.__new__', 'socket.connect', 'socket.bind', 'socket.getaddrinfo',
    'socket.gethostbyname', 'socket.gethostbyaddr', 'socket.sethostname',
    'socket.getnameinfo',
    # starting other programs
    'subprocess.Popen', 'os.system', 'os.exec', 'os.fork', 'os.forkpty',
    'os.posix_spawn', 'os.spawn', 'os.startfile', 'pty.spawn',
    # native code
    'ctypes.dlopen',
    'ctypes.call_function', 'ctypes.set_exception',
    # process control
    'os.kill', 'os.killpg',
    # windows registry
    'winreg.OpenKey', 'winreg.CreateKey', 'winreg.SetValue',
)

# Events that change the filesystem. Their path arguments have to be inside the
# snippet's temp folder.
_FS_EVENTS = (
    'os.remove', 'os.rename', 'os.replace', 'os.mkdir', 'os.rmdir',
    'os.chmod', 'os.chown', 'os.link', 'os.symlink', 'os.truncate',
    'os.utime',
)

# os.open() reports the intent in its flags rather than in a mode string.
_WRITE_FLAGS = ('O_WRONLY', 'O_RDWR', 'O_CREAT', 'O_APPEND', 'O_TRUNC')


def _read_roots(workdir):
    """Folders a snippet may read from: its own folder, plus what the Python
    installation and the fonts need in order to import and draw."""
    roots = [workdir]
    for entry in list(sys.path):
        if entry:
            roots.append(entry)
    roots.extend([sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix])
    if os.name == 'nt':
        for var in ('SYSTEMROOT', 'WINDIR', 'PROGRAMFILES'):
            value = os.environ.get(var)
            if value:
                roots.append(value)
    else:
        roots.extend(['/usr/lib', '/usr/local/lib', '/lib', '/lib64',
                      '/usr/share', '/etc/fonts', '/etc/localtime',
                      '/etc/timezone', '/sys/fs/cgroup', '/proc/cpuinfo', f'/proc/{os.getpid()}'])
    return tuple(roots)


def _make_path_helpers(workdir, read_roots):
    """Path checks bound into the hook, so nothing is looked up on a module the
    snippet could edit."""
    realpath = os.path.realpath
    normcase = os.path.normcase
    sep = os.sep

    def normalise(path):
        if isinstance(path, bytes):
            try:
                path = os.fsdecode(path)
            except Exception:                          # noqa: BLE001
                return ''
        if not isinstance(path, str):
            return ''
        try:
            return normcase(realpath(path))
        except (OSError, ValueError):
            return normcase(os.path.abspath(path))

    write_roots = (normalise(workdir),)
    read_roots = tuple(normalise(root) for root in read_roots if root)

    def inside(target, roots):
        if not target:
            return False
        for root in roots:
            if target == root or target.startswith(root + sep):
                return True
        return False

    return normalise, inside, write_roots, read_roots


def install_guard(workdir):
    """Install the audit hook. Every value it uses is a default argument, so
    editing this module afterwards changes nothing."""
    if globals().get('_GUARD_INSTALLED'):
        return
    normalise, inside, write_roots, read_roots = _make_path_helpers(
        workdir, _read_roots(workdir))

    blocked = frozenset(_BLOCKED_EVENTS)
    fs_events = frozenset(_FS_EVENTS)
    write_flags = tuple(getattr(os, name) for name in _WRITE_FLAGS
                        if hasattr(os, name))

    def hook(event, args, _blocked=blocked, _fs=fs_events, _wf=write_flags,
             _inside=inside, _norm=normalise, _write_roots=write_roots,
             _read_roots=read_roots):
        if event in _blocked:
            raise PermissionError(
                f'The snippet brake refused {event}.')

        if event == 'open':
            path, mode, flags = args[0], args[1], args[2]
            if path is None or isinstance(path, int):
                return
            writing = bool(mode) and any(c in mode for c in 'wax+')
            if not writing and isinstance(flags, int) and flags:
                writing = any(flags & flag for flag in _wf)
            target = _norm(path)
            if writing:
                if not _inside(target, _write_roots):
                    raise PermissionError(
                        'The snippet brake refused a write outside the '
                        f'temporary folder: {target}')
            elif not _inside(target, _read_roots):
                raise PermissionError(
                    'The snippet brake refused a read outside the temporary '
                    f'folder: {target}')
            return

        if event in _fs:
            for arg in args:
                if isinstance(arg, (str, bytes)):
                    if not _inside(_norm(arg), _write_roots):
                        raise PermissionError(
                            'The snippet brake refused a change outside the '
                            'temporary folder.')
                    break

    sys.addaudithook(hook)
    # Hooks cannot be removed, only added, so calling this again can only add
    # more brakes. The rules live in the closure above, not in this module.
    globals()['_GUARD_INSTALLED'] = True


# --------------------------------------------------------------------------
# A smaller builtins table: open/eval/exec are absent, and imports go through
# the allowlist. This is what the snippet's own code sees.
# --------------------------------------------------------------------------
_SAFE_BUILTIN_NAMES = (
    'abs all any ascii bin bool bytearray bytes callable chr complex dict dir '
    'divmod enumerate filter float format frozenset hash hex id int isinstance '
    'issubclass iter len list map max min next object oct ord pow print range '
    'repr reversed round set slice sorted str sum tuple type zip'
).split()

_SAFE_EXCEPTIONS = (
    'Exception ValueError TypeError KeyError IndexError RuntimeError '
    'ArithmeticError ZeroDivisionError StopIteration NotImplementedError '
    'AttributeError NameError AssertionError LookupError OSError OverflowError '
    'PermissionError ImportError UnboundLocalError IndentationError'
).split()


def _safe_builtins(allowed_imports):
    table = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES
             if hasattr(builtins, name)}
    for name in _SAFE_EXCEPTIONS:
        if hasattr(builtins, name):
            table[name] = getattr(builtins, name)
    table['True'] = True
    table['False'] = False
    table['None'] = None
    table['__build_class__'] = builtins.__build_class__

    allowed = frozenset(allowed_imports) | {'_strptime'}
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            raise ImportError('Relative imports are not allowed in a snippet.')
        root = str(name).split('.')[0]
        if root not in allowed:
            raise ImportError(f'`{root}` is not a library a snippet may import.')
        return real_import(name, globals, locals, fromlist, level)

    table['__import__'] = guarded_import
    return table


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main(argv):
    if len(argv) < 2:
        print('snippet_runner: missing work directory')
        return 2

    workdir = os.path.realpath(argv[1])
    dataset = argv[2] if len(argv) > 2 else ''
    os.chdir(workdir)

    with open(os.path.join(workdir, 'policy.json'), encoding='utf-8') as handle:
        policy = json.load(handle)
    allowed_imports = policy.get('allowed_imports') or []
    # The view fills this in from the snippet's own imports. The fallback keeps
    # a hand-written policy.json sane.
    preload_modules = policy.get('preload') or [
        'pandas', 'numpy', 'sklearn', 'scipy', 'matplotlib', 'seaborn']
    timeout = float(policy.get('timeout') or 20)

    _set_limits(timeout)

    with open(os.path.join(workdir, 'user_code.py'), encoding='utf-8') as handle:
        code = handle.read()

    # Everything the snippet asked for is loaded here, before any check exists.
    preload(preload_modules)

    pd = sys.modules.get('pandas')
    df = None
    dataset_path = os.path.join(workdir, dataset) if dataset else ''
    if dataset_path and pd is not None:
        try:
            df = pd.read_csv(dataset_path)
            print(f'[ok] dataset loaded: {df.shape[0]} rows x {df.shape[1]} cols')
        except Exception as exc:                      # noqa: BLE001
            print(f'[warn] dataset could not be loaded: {exc}')

    install_guard(workdir)

    namespace = {
        '__name__': '__main__',
        '__builtins__': _safe_builtins(allowed_imports),
        'df': df,
        'pd': pd,
        'np': sys.modules.get('numpy'),
        'DATASET_PATH': dataset_path,
    }

    try:
        exec(compile(code, '<snippet>', 'exec'), namespace)
    except SystemExit:
        pass
    except BaseException:
        traceback.print_exc(limit=MAX_ERROR_LINES)
        sys.stdout.flush()
        return 1

    sys.stdout.flush()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
