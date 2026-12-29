"""Policy for the optional "Run" button (code execution).

The feature lets the local assistant write a short Python snippet and the user
press Run to see what it prints. It is off unless the user turns it on, and when
it is on, three things apply:

1. Static check (``validate_code``)
   The snippet is parsed with :mod:`ast` before anything runs. Every import has
   to be on the allowlist below, and the dangerous builtins (``eval``, ``exec``,
   ``open``, ``__import__`` ...) and dunder attribute access are refused. This
   is the check the snippet's own code answers to.

2. Preloading (``collect_imports``)
   The modules the snippet names are imported in the child process *before* any
   check is installed, so a library's own internals (``unittest``, ``tempfile``,
   ``atexit`` and so on) never meet the allowlist. Only the snippet's own
   ``import`` statements do.

3. Brakes in the child process (``analyzer/snippet_runner.py``)
   A separate process, a throw-away temp folder, a minimal environment, a
   restricted builtins table, a timeout, and an audit hook that refuses sockets,
   new processes, native libraries and file changes outside the temp folder.

None of that is a security boundary. The snippet runs with the user's own
permissions, and code written to get around Python-level checks can. The brakes
exist to stop ordinary mistakes, and the README and the UI say so in those
words. Only code the user has read should be run here.
"""

import ast

# Libraries a snippet may import: data libraries plus safe standard-library
# helpers. Anything that opens sockets, starts processes or reaches the
# filesystem at a low level is deliberately absent.
ALLOWED_IMPORTS = frozenset({
    # data / machine learning
    'pandas', 'numpy', 'sklearn', 'scipy',
    # plotting
    'matplotlib', 'seaborn',
    # maths and statistics
    'math', 'statistics', 'decimal', 'fractions', 'numbers', 'cmath',
    # text and containers
    're', 'string', 'textwrap', 'json', 'csv', 'pprint', 'difflib',
    'collections', 'itertools', 'functools', 'operator', 'copy', 'bisect',
    'heapq', 'array', 'enum', 'dataclasses', 'typing', 'unicodedata',
    'hashlib', 'base64', 'struct', 'zipfile', 'gzip',
    # time
    'datetime', 'time', 'calendar', 'zoneinfo',
    # noise control
    'warnings', 'random',
})

# Names a snippet may not reference at all. ``open`` and friends would step
# outside the temp folder; ``eval``/``exec``/``__import__`` would slip past the
# import allowlist.
FORBIDDEN_NAMES = frozenset({
    'eval', 'exec', 'compile', '__import__', 'open', 'input', 'breakpoint',
    'globals', 'locals', 'vars', 'getattr', 'setattr', 'delattr',
    'memoryview', 'help', 'exit', 'quit', '__builtins__', '__loader__',
    '__spec__', '__package__',
})

# Snippets are short by nature; a huge one is a smell.
MAX_CODE_BYTES = 100_000

_FRIENDLY_LIST = ('pandas, numpy, scikit-learn, matplotlib, seaborn and the '
                  'maths/statistics modules')


def _not_allowed(module):
    name = module or 'that module'
    return (f'`{name}` is not a library a snippet may use. '
            f'Allowed: {_FRIENDLY_LIST}.')


def validate_code(code):
    """Check a snippet before it is written to disk.

    Returns ``None`` when the code is acceptable, or a short message that is
    safe to show in the UI when it is not.
    """
    if not isinstance(code, str):
        return 'The code must be text.'
    if not code.strip():
        return 'There is no code to run.'
    if len(code.encode('utf-8', 'replace')) > MAX_CODE_BYTES:
        return f'The code is too long (limit {MAX_CODE_BYTES // 1000} KB).'

    try:
        tree = ast.parse(code, filename='<snippet>', mode='exec')
    except SyntaxError as exc:
        line = f' on line {exc.lineno}' if exc.lineno else ''
        return f'Syntax error{line}: {exc.msg}'
    except ValueError as exc:
        return f'The code could not be parsed: {exc}'

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                if root not in ALLOWED_IMPORTS:
                    return _not_allowed(root)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return 'Relative imports are not allowed in a snippet.'
            root = (node.module or '').split('.')[0]
            if root not in ALLOWED_IMPORTS:
                return _not_allowed(root)
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                return f'`{node.id}` is not allowed in a snippet.'
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith('__') and node.attr.endswith('__'):
                return f'Access to `.{node.attr}` is not allowed in a snippet.'

    return None


def collect_imports(code):
    """The modules a snippet names, in order, for preloading.

    ``from sklearn.linear_model import Ridge`` yields ``sklearn.linear_model``
    and ``sklearn.linear_model.Ridge``; the second usually fails to import as a
    module and is ignored, but when the name is a submodule it is the one that
    has to be loaded early. Validation runs first, so anything here is either an
    allowed module or a name inside one.
    """
    wanted = ['pandas', 'numpy']          # needed for ``df`` and the dataset
    try:
        tree = ast.parse(code, filename='<snippet>', mode='exec')
    except (SyntaxError, ValueError):
        return wanted

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                wanted.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if module:
                wanted.append(module)
                for alias in node.names:
                    if alias.name != '*':
                        wanted.append(f'{module}.{alias.name}')

    seen, ordered = set(), []
    for name in wanted:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered
