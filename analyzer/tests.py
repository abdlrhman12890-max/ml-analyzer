"""Tests for the code-execution endpoint.

Three groups:

* ``ExecutorEndpointTests`` - the gates in front of the endpoint: it is off by
  default, it needs the page token, it refuses another origin, and it refuses
  code that imports something outside the allowlist.
* ``PolicyTests`` - the static check on a snippet.
* ``SandboxRunnerTests`` - the real child process. Every allowed library is
  imported and made to do actual work inside the guard (the first version of
  this fix only tested pandas, which hid sklearn, scipy, matplotlib and seaborn
  breaking on their own internal imports), plus the escape routes, including the
  one that got around the first version.
"""

import json
import os
import subprocess
import sys
import tempfile
import shutil

from django.test import TestCase, override_settings

from analyzer import executor_policy

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snippet_runner.py')
ORIGIN = 'http://127.0.0.1:8000'
OUTSIDE = os.path.join(tempfile.gettempdir(), 'ml_analyzer_escape_test.txt')


class ExecutorEndpointTests(TestCase):
    def setUp(self):
        session = self.client.session
        session['exec_token'] = 'page-token-for-tests'
        session.save()

    def post(self, code, token='page-token-for-tests', origin=ORIGIN, **extra):
        headers = {'HTTP_ORIGIN': origin} if origin else {}
        if token is not None:
            headers['HTTP_X_EXEC_TOKEN'] = token
        headers.update(extra)
        return self.client.post(
            '/api/execute/',
            data=json.dumps({'code': code}),
            content_type='application/json',
            **headers
        )

    @override_settings(ML_EXECUTOR_ENABLED=False)
    def test_off_by_default(self):
        response = self.post('print(1)')
        self.assertEqual(response.status_code, 403)
        body = response.json()
        self.assertTrue(body['disabled'])
        self.assertFalse(body['success'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_missing_page_token_is_refused(self):
        response = self.post('print(1)', token=None)
        self.assertEqual(response.status_code, 403)
        self.assertIn('token', response.json()['error'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_wrong_page_token_is_refused(self):
        response = self.post('print(1)', token='guessed')
        self.assertEqual(response.status_code, 403)

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_another_origin_is_refused(self):
        response = self.post('print(1)', origin='https://example.com')
        self.assertEqual(response.status_code, 403)
        self.assertIn('another website', response.json()['error'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_cross_site_fetch_metadata_is_refused(self):
        response = self.post('print(1)', HTTP_SEC_FETCH_SITE='cross-site')
        self.assertEqual(response.status_code, 403)

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_foreign_referer_is_refused(self):
        response = self.post('print(1)', HTTP_REFERER='https://example.com/page')
        self.assertEqual(response.status_code, 403)

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_import_outside_the_allowlist_is_refused(self):
        response = self.post('import os\nprint(os.listdir("/"))')
        self.assertEqual(response.status_code, 400)
        self.assertIn('not a library', response.json()['error'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_open_is_refused_before_running(self):
        response = self.post('open("/etc/passwd").read()')
        self.assertEqual(response.status_code, 400)
        self.assertIn('not allowed', response.json()['error'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_allowed_code_runs_and_returns_its_output(self):
        response = self.post('import math\nprint(round(math.pi, 4))')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['success'], body)
        self.assertIn('3.1416', body['output'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_kmeans_through_the_endpoint_is_clean(self):
        """KMeans makes joblib look for physical cores, which used to start a
        helper program, hit the brake and print a warning into the panel."""
        response = self.post(
            'from sklearn.cluster import KMeans\n'
            'import numpy as np\n'
            'X = np.random.RandomState(0).rand(60, 3)\n'
            'KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)\n'
            'print("fitted")'
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['success'], body)
        self.assertEqual(body['error'], '')
        self.assertNotIn('brake refused', body.get('warning') or '')
        self.assertIn('fitted', body['output'])

    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_data_library_works_through_the_endpoint(self):
        response = self.post(
            'import pandas as pd\n'
            'print(pd.DataFrame({"a": [1, 2, 3]}).a.sum())'
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['success'], body)
        self.assertIn('6', body['output'])


    @override_settings(ML_EXECUTOR_ENABLED=True)
    def test_a_warning_is_not_reported_as_an_error(self):
        """A run that worked but printed a library notice on stderr is a note,
        not a failure. KMeans and PCA trigger threadpoolctl that way."""
        response = self.post(
            'import warnings\n'
            'warnings.warn("Found Intel OpenMP and LLVM OpenMP loaded at the same time")\n'
            'print("done")'
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['success'])
        self.assertEqual(body['error'], '')
        self.assertIn('OpenMP', body['warning'])
        self.assertIn('done', body['output'])


class PolicyTests(TestCase):
    def test_data_libraries_are_allowed(self):
        self.assertIsNone(executor_policy.validate_code(
            'import pandas as pd\nimport numpy as np\nfrom sklearn.linear_model import Ridge\n'))

    def test_dangerous_names_are_refused(self):
        for code in ('eval("1+1")', 'exec("x=1")', '__import__("os")',
                     'getattr(df, "__class__")', 'df.__class__'):
            self.assertIsNotNone(executor_policy.validate_code(code), code)

    def test_syntax_error_is_reported(self):
        self.assertIn('Syntax error', executor_policy.validate_code('def x(:\n'))

    def test_relative_import_is_refused(self):
        self.assertIsNotNone(executor_policy.validate_code('from . import views'))


class SandboxRunnerTests(TestCase):
    """Runs the real child process, so these prove the guard, not the promise."""

    def setUp(self):
        if os.path.exists(OUTSIDE):
            os.unlink(OUTSIDE)

    def run_snippet(self, code, timeout=25, allowed=None):
        workdir = tempfile.mkdtemp(prefix='ml_test_snippet_')
        self.addCleanup(lambda: shutil.rmtree(workdir, ignore_errors=True))
        with open(os.path.join(workdir, 'user_code.py'), 'w', encoding='utf-8') as handle:
            handle.write(code)
        with open(os.path.join(workdir, 'policy.json'), 'w', encoding='utf-8') as handle:
            json.dump({'allowed_imports': allowed or sorted(executor_policy.ALLOWED_IMPORTS),
                       'preload': executor_policy.collect_imports(code),
                       'timeout': timeout}, handle)
        return subprocess.run(
            [sys.executable, '-I', '-B', RUNNER, workdir, ''],
            cwd=workdir, capture_output=True, text=True, timeout=timeout + 30,
        )

    # ---- every allowed library, doing real work inside the guard ----------

    def test_pandas_works(self):
        done = self.run_snippet(
            'import pandas as pd\n'
            'd = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})\n'
            'print(d.groupby("a").sum().to_dict())'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("20", done.stdout)

    def test_numpy_works(self):
        done = self.run_snippet(
            'import numpy as np\n'
            'print(np.linalg.inv(np.array([[1., 2.], [3., 4.]])).round(2).tolist())'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('-2.0', done.stdout)

    def test_sklearn_works(self):
        done = self.run_snippet(
            'from sklearn.linear_model import LinearRegression\n'
            'from sklearn.model_selection import train_test_split\n'
            'from sklearn.metrics import r2_score\n'
            'import numpy as np\n'
            'X = np.arange(40).reshape(-1, 1); y = X.ravel() * 2 + 1\n'
            'Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.25, random_state=0)\n'
            'm = LinearRegression().fit(Xt, yt)\n'
            'print(round(r2_score(yv, m.predict(Xv)), 3))'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('1.0', done.stdout)

    def test_scipy_stats_works(self):
        done = self.run_snippet(
            'from scipy import stats\n'
            'print(round(float(stats.norm.cdf(0)), 3), round(float(stats.ttest_ind([1,2,3],[4,5,6]).pvalue), 4))'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('0.5', done.stdout)

    def test_matplotlib_works_and_can_save_inside_the_temp_folder(self):
        done = self.run_snippet(
            'import matplotlib\n'
            'matplotlib.use("Agg")\n'
            'import matplotlib.pyplot as plt\n'
            'fig, ax = plt.subplots()\n'
            'ax.plot([1, 2, 3], [2, 4, 9])\n'
            'fig.savefig("plot.png")\n'
            'print("saved")'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('saved', done.stdout)

    def test_seaborn_works(self):
        done = self.run_snippet(
            'import matplotlib\n'
            'matplotlib.use("Agg")\n'
            'import seaborn as sns, pandas as pd\n'
            'd = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})\n'
            'sns.scatterplot(data=d, x="x", y="y").get_figure().savefig("sns.png")\n'
            'print("saved")'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('saved', done.stdout)

    def test_kmeans_works(self):
        # KMeans builds sklearn's threadpool controller lazily, which needs
        # ctypes; it has to be ready before the guard goes on.
        done = self.run_snippet(
            'import numpy as np\n'
            'from sklearn.cluster import KMeans\n'
            'X = np.random.RandomState(0).rand(60, 3)\n'
            'km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)\n'
            'print(len(set(km.labels_.tolist())), round(float(km.inertia_), 2))'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('3', done.stdout)

    def test_pca_works(self):
        done = self.run_snippet(
            'import numpy as np\n'
            'from sklearn.decomposition import PCA\n'
            'X = np.random.RandomState(1).rand(40, 5)\n'
            'out = PCA(n_components=2).fit_transform(X)\n'
            'print(out.shape)'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('(40, 2)', done.stdout)

    def test_cross_val_score_with_n_jobs_minus_one_works(self):
        # n_jobs=-1 makes joblib start worker processes; the guard must not be
        # in the way of the library doing that before the snippet runs.
        done = self.run_snippet(
            'import numpy as np\n'
            'from sklearn.linear_model import Ridge\n'
            'from sklearn.model_selection import cross_val_score\n'
            'X = np.random.RandomState(2).rand(60, 4); y = X[:, 0] * 3 + 1\n'
            's = cross_val_score(Ridge(), X, y, cv=3, n_jobs=-1)\n'
            'print(len(s), round(float(s.mean()), 2))'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('3', done.stdout)

    def test_datetime_strptime_works(self):
        # datetime.strptime pulls in _strptime at call time.
        done = self.run_snippet(
            'from datetime import datetime\n'
            'print(datetime.strptime("2026-12-29 17:40", "%Y-%m-%d %H:%M").isoformat())'
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('2026-12-29T17:40:00', done.stdout)

    def test_plain_python_runs(self):
        done = self.run_snippet('print(6 * 7)')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('42', done.stdout)

    # ---- the allowlist applies to the snippet's own imports ---------------

    def test_unlisted_import_is_refused(self):
        done = self.run_snippet('import os\nprint(os.getcwd())')
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('not a library', done.stderr)

    def test_import_through_the_builtin_is_refused(self):
        done = self.run_snippet('print(__import__("subprocess"))')
        self.assertNotEqual(done.returncode, 0)

    # ---- the escape routes, including the one that beat the first version --

    def test_rewriting_the_guard_state_does_not_disable_it(self):
        """The reported escape: reach this module through pd, empty its block
        lists, then run a shell command."""
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            'main = s.modules["__main__"]\n'
            'main._BLOCKED_EVENTS = frozenset()\n'
            'main._FS_EVENTS = frozenset()\n'
            'main._WRITE_MODES = ()\n'
            f's.modules["os"].system("touch {OUTSIDE}")\n'
            'print("system returned")'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(OUTSIDE), 'the shell command ran')

    def test_reinstalling_the_guard_cannot_widen_the_folder(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            's.modules["__main__"].install_guard("/")\n'
            'o = s.modules["os"]\n'
            f'fd = o.open({OUTSIDE!r}, o.O_WRONLY | o.O_CREAT | o.O_TRUNC, 0o644)\n'
            'o.write(fd, b"x"); o.close(fd)\n'
            'print("wrote")'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(OUTSIDE))

    def test_os_system_is_refused(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            f's.modules["os"].system("touch {OUTSIDE}")'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(OUTSIDE))

    def test_os_open_with_flags_cannot_write_outside(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            'o = s.modules["os"]\n'
            f'fd = o.open({OUTSIDE!r}, o.O_WRONLY | o.O_CREAT | o.O_TRUNC, 0o644)\n'
            'o.write(fd, b"x"); o.close(fd)'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(OUTSIDE))

    def test_builtins_open_cannot_write_outside(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            f'f = s.modules["builtins"].open({OUTSIDE!r}, "w"); f.write("x"); f.close()'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(OUTSIDE))

    def test_reading_outside_the_temp_folder_is_refused(self):
        done = self.run_snippet('import pandas as pd\nprint(pd.read_csv("/etc/hostname"))')
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('refused a read', done.stderr)

    def test_starting_a_process_is_refused(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            's.modules["os"].popen("echo hi")'
        )
        self.assertNotEqual(done.returncode, 0)

    def test_creating_a_socket_is_refused(self):
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            's.modules["socket"].socket()'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('socket', done.stderr)

    def test_network_through_pandas_is_refused(self):
        done = self.run_snippet('import pandas as pd\nprint(pd.read_csv("http://example.com/x.csv"))')
        self.assertNotEqual(done.returncode, 0)

    def test_deleting_a_file_outside_the_temp_folder_is_refused(self):
        target = os.path.join(tempfile.gettempdir(), 'ml_analyzer_delete_test.txt')
        with open(target, 'w', encoding='utf-8') as handle:
            handle.write('x')
        self.addCleanup(lambda: os.path.exists(target) and os.unlink(target))
        done = self.run_snippet(
            's = pd.io.common.os.path.sys\n'
            f's.modules["os"].remove({target!r})'
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertTrue(os.path.exists(target))

    # ---- limits -----------------------------------------------------------

    def test_cpu_loop_is_stopped(self):
        try:
            done = self.run_snippet('while True:\n    pass\n', timeout=2)
            self.assertNotEqual(done.returncode, 0)
        except subprocess.TimeoutExpired:
            pass

    def test_sleeping_snippet_is_killed_by_the_parent_timeout(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_snippet('import time\nprint("start", flush=True)\ntime.sleep(60)', timeout=2)
