# Smart ML Dataset Analyzer

A Django web app that takes any CSV, works out whether the last column is a classification or regression target, runs a full preprocessing pipeline, trains and compares nine models, and returns the best one with feature importances, a confusion matrix, a ROC curve and a PDF report. A built-in chat assistant can also write analysis code against the uploaded dataset and run it on the spot.

![The ML Analyzer dashboard after a finished analysis](dashboard.png)

*The dashboard after analysing a CSV: the uploaded file, the data overview, the winning model with its accuracy, the preprocessing steps the app applied, and the feature importance, ROC and confusion matrix charts.*

## What it does

1. **Upload a CSV.** The last column is treated as the target. Fewer than 15 distinct values counts as classification, otherwise regression.
2. **Preprocessing, automatic and logged back to the UI:** drops ID, index and rank columns and duplicate sales columns; drops rows with a missing target; IQR outlier removal on the target and on numeric features for regression; target encoding for categoricals with more than 20 values, label encoding below that; mean and mode imputation; pairwise multiply and ratio features from the first few numeric columns; `log1p` on the target when values exceed 1000; `StandardScaler`, then `SelectKBest` keeps the top 10 features.
3. **Model comparison.** Nine classifiers (Random Forest, Gradient Boosting, AdaBoost, Extra Trees, Decision Tree, Logistic Regression, KNN, SVM, Gaussian Naive Bayes) or nine regressors (the same tree and ensemble set plus Linear Regression, Ridge, Lasso). Classification ranks on 0.7 x weighted F1 plus 0.3 x accuracy, regression on R2. Everything is scored on one 80/20 split.
4. **Results in the browser.** Dataset overview, the preprocessing steps that were applied, the full score table, the winning model, top 5 feature importances, confusion matrix, and ROC/AUC for two-class targets.
5. **PDF report.** One click builds a ReportLab PDF with the overview and preprocessing tables, score comparison charts, feature importance chart, confusion matrix and ROC curve, plus a summary of any code the assistant ran.
6. **AI assistant.** A floating chat panel that receives the analysis summary as context. When it replies with a Python block, the block gets a **Run** button: the code executes in a separate persistent virtualenv with `df` already loaded from the uploaded CSV, missing imports are installed automatically, and the output or error comes back into the chat. A **PDF** button folds that snippet and its output into the report.

## Interface

One page, no navigation beyond it.

- **Upload card:** drag and drop zone plus file picker for `.csv`, upload progress bar, then the analysis runs.
- **Three summary cards:** data overview (rows, missing percentage, target column), best model (name, problem type, accuracy or R2), and the preprocessing steps that were applied.
- **Analysis Results row:** horizontal feature importance bars, an ROC curve panel, and a confusion matrix.
- **Download Report card:** builds and downloads `ML_Analysis_Report.pdf`.
- **Chat widget:** a floating button that opens a chat window with a maximise toggle.

The frontend is vanilla HTML, CSS and JS under `analyzer/templates` and `analyzer/static`. No build step, no frontend framework.

## Running it locally

Requires Python 3.10 or newer (3.12 or 3.13 is the safest choice for prebuilt pandas and NumPy wheels).

**Windows:** install Python 3.12 or 3.13 from python.org with "Add python.exe to PATH" ticked, then double-click `run.bat`. On the first run it creates a virtualenv named `venv`, installs `requirements.txt`, applies migrations, starts the server and opens http://127.0.0.1:8000/. Later runs start in seconds. The first run needs internet and a few minutes.

**Linux / macOS:** `chmod +x run.sh && ./run.sh` does the same thing.

If you would rather do it by hand, the same steps are:

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

On macOS or Linux, the same steps by hand:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

The AI chat needs a local [Ollama](https://ollama.com) server with the `qwen3-coder` model:

```bash
ollama pull qwen3-coder
```

Without Ollama, upload, analysis, charts and the PDF report still work. Only the chat panel errors.

The **Run** button is off by default. It executes Python on your machine, so it is a development tool rather than a service; see [Code execution](#code-execution-optional) below for what it does and how to switch it on. When it is off the assistant still answers and still writes code, it just does not run.

## Code execution (optional)

The chat panel can show a **Run** button under each Python block. Pressing it sends the code to `/api/execute/`, which runs it in a separate Python process so the result can be printed in the chat. That is convenient, and it is also the only part of this project that executes code.

**It runs as you.** The snippet runs on your machine with your own permissions. If it wants to read a file you can read, it can. If it wants to change a file you can change, it can. Only press Run on code you have read and understand, and never on code from someone you do not trust. This is the single most important sentence in this section.

**It is off by default.** With no configuration the endpoint answers `403` and the UI says so. To use it, start the app with the environment variable set, for one session:

```
:: Windows (cmd), before run.bat
set ML_ANALYZER_ENABLE_CODE_EXEC=1

# macOS / Linux
export ML_ANALYZER_ENABLE_CODE_EXEC=1
```

`run.bat` and `run.sh` carry that line commented out, so uncommenting it is enough.

**Only this page can call it.** The dashboard prints a random token into the page and stores it in the session; every Run request has to send it back. On top of that the endpoint checks the browser's `Origin`, `Referer` and `Sec-Fetch-Site` headers, and CORS only allows `http://127.0.0.1:8000` and `http://localhost:8000`. Another website cannot read the token, so a page you did not open cannot make your browser run code here. (If you serve the app on a different port, add that origin to `CORS_ALLOWED_ORIGINS` and `ML_EXECUTOR_ALLOWED_ORIGINS` in `backend/settings.py`.)

**The imports are fixed.** `analyzer/executor_policy.py` holds the allowlist: pandas, NumPy, scikit-learn, scipy, matplotlib, seaborn and the maths/statistics standard-library modules. A snippet that imports anything else is refused before it runs, and nothing is ever installed on demand; the old code pip-installed whatever the snippet named, and that is gone. The modules a snippet asks for are imported in the child process before any check exists, so a library's own internals are not filtered; the allowlist only applies to the snippet's own `import` statements.

**Brakes, not a wall.** Inside the child process there is a throw-away temp folder with a copy of the dataset, a small environment (`HOME` and `TMP` pointed at that folder, nothing inherited), a restricted builtins table (`open`, `eval`, `exec`, `__import__` are absent), a 20 second timeout (`ML_EXECUTOR_TIMEOUT_SECONDS`), CPU/memory/file-size limits on Linux and macOS, and an audit hook that refuses new sockets, new processes, native libraries and file changes outside the temp folder. Those checks catch ordinary mistakes: a stray `import os`, a `read_csv` from a URL, a write to the wrong path, a loop that never ends. They are Python-level checks in an ordinary process, and code written to get around them can. The tests in `analyzer/tests.py` include an attempt that got past the first version of these checks; it is kept there as a regression test and as a reminder of what this is. Treat the whole thing as a brake, not a boundary.

**If you want real isolation, use a container.** This is optional; nothing here needs it, and the app works exactly as described above without it. Running the whole app inside a container puts the snippet behind the container's boundary instead of a Python-level check:

```bash
docker run --rm -it -p 127.0.0.1:8000:8000 -v "$PWD":/app -w /app \
  -e ML_ANALYZER_ENABLE_CODE_EXEC=1 python:3.12-slim \
  bash -c "pip install -r requirements.txt && python manage.py migrate && python manage.py runserver 0.0.0.0:8000"
```

Mount only the folder you want the app to see, because inside the container the snippet can reach everything the container can. On Windows this means Docker Desktop with WSL 2. A container or a VM is the only way to get a real boundary here; the Python checks above are not one.

**What the assistant is told.** The chat prompt says the code does not run by itself, that `df` is already loaded, which imports are allowed, and that the code should work from `df` rather than reading files or opening connections, so the model writes code that fits.

**Not verified on Windows.** Everything in this section was tested on Linux with Python 3.10 and the libraries listed in `requirements.txt`. The Windows-specific parts are the missing `resource` limits, the `creationflags` that hide the console window, and the font and `SYSTEMROOT` paths the read checks allow; they were written for Windows but not run on it.

## Stack

- Django 6 and Django REST Framework, with all the logic in `analyzer/views.py`
- pandas, NumPy and scikit-learn for the pipeline and the models
- ReportLab for the PDF, with every chart drawn from ReportLab primitives, no image files
- Vanilla JS and CSS for the frontend
- SQLite, Django's default, unused for now
- Ollama with qwen3-coder for the assistant, optional

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Dashboard |
| POST | `/api/analyze/` | Upload a CSV, run the pipeline, return the results as JSON |
| POST | `/api/report/` | Build the PDF from the last analysis |
| POST | `/api/chat/` | Proxy a message to the local Ollama model |
| POST | `/api/execute/` | Run Python written by the assistant against the uploaded dataset |

## Limits

- **Development server, not a deployment.** `DEBUG` is on, `ALLOWED_HOSTS` is empty, the secret key is in the repo, and there is no authentication. The Logout button is decorative. CORS is limited to the two localhost origins this app is served from.
- **One user at a time.** The analysis context is a module level dict, so two browsers uploading at once would overwrite each other's dataset.
- **`/api/execute/` runs Python on the host machine as the user.** It is off by default, takes only allowlisted data libraries, answers only the page this app served, and is stopped after 20 seconds. The checks around it are brakes against mistakes, not a security boundary. See [Code execution](#code-execution-optional). Do not expose the app to a network.
- **Heuristics, not guarantees.** The target is assumed to be the last column, classification is guessed from a count of unique values, and some dropped columns are matched by name, which suits the datasets this was built against.
- **The scores are a baseline.** One 80/20 split, no cross-validation, no hyperparameter tuning, no class imbalance handling. A high number here means the pipeline ran, not that a model is ready for production.
- **Small leaks and clamps.** Target encoding is computed on the whole dataset before the split, which leaks a little target information into the features. Negative R2 is clamped to 0 in the ranking and the UI.
- **Charts are binary.** ROC and AUC appear only for two-class targets, and both the UI matrix and the PDF matrix are laid out for a 2x2 confusion matrix, so multi-class results show only a slice.
- **Repo hygiene.** `db.sqlite3`, `__pycache__` and `catboost_info` (left over from an experiment) are committed, there is no `.gitignore`, and `requirements.txt` has no pinned versions.
