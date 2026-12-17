# Developer guide — voteclf-h2o

This file is the map of the repository: what every path is for, how the
local `lib/h2o.jar` is started, and where to change behaviour. User-facing
install and run steps live in [README.md](README.md).

The GLM is **H2O 3.42.0.1 running in Java**. Python is the orchestrator
(filters, SVM, GLVQ, vote, CLI). RapidMiner is not used.

---

## Layout

```
voteclf-h2o/
├── README.md                 how to run, change settings, use your own data
├── DEVELOPER.md              this file
├── LICENSE                   MIT (this repo). H2O is Apache-2.0
├── Dockerfile                pinned Python, Java 25 and libraries
├── requirements.lock         exact versions behind the published numbers
├── .github/workflows/        builds the image and checks the numbers on GitHub
├── pyproject.toml            package name, pin h2o==3.42.0.1, script `voteclf`
├── .gitignore                includes lib/h2o.jar (too large for GitHub)
├── lib/
│   ├── .gitkeep              keeps the folder in git
│   └── h2o.jar               Java engine (~247 MB). Fetch after clone
├── scripts/
│   ├── fetch_h2o_jar.py      copy/download h2o.jar into lib/
│   ├── start_h2o.bat         optional: java -jar lib/h2o.jar
│   ├── fetch_uci.py          optional: download the data without training
│   ├── reproduce.py          fetch data, bench both, compare with the paper table
│   └── make_demo.py          regenerate demo CSVs
├── voteclf/                  the package
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py             extra glm keys: nthreads, port, max_mem, jar
│   ├── xml_import.py
│   ├── data.py
│   ├── labels.py
│   ├── engine.py             glm_backend: "h2o"
│   ├── bench.py              Original vs Reduced, median timings, `expected` check
│   ├── fetch.py              automatic UCI download + checksums
│   ├── env.py                versions and CPU written into every report
│   ├── metrics.py
│   ├── javarandom.py
│   ├── preprocess/           train-only feature filters
│   └── models/
│       ├── svm.py            sklearn SVC
│       ├── glm.py            starts lib/h2o.jar, trains H2O GLM
│       ├── lvq.py
│       └── vote.py
├── examples/                 demo / har / hapt / aal YAML + demo CSVs
└── tests/
    ├── test_demo.py          skipped if h2o is not installed
    └── test_xml.py
```

`outputs/` is created at runtime and is gitignored.

---

## Why `lib/h2o.jar` is in the project

`pip install h2o` is a **Python client**. Training happens in a JVM process
started from a standalone `h2o.jar`.

This repo keeps that jar at a **fixed path** so a clone does not depend on
whatever copy sits inside site-packages:

```
lib/h2o.jar
```

GitHub rejects files over 100 MB; this jar is ~247 MB, so it is gitignored.
The pip package carries the same file, so this copy is optional:

```bash
python scripts/fetch_h2o_jar.py
```

Docker never needs this step: the image already contains the jar.

`voteclf/models/glm.py` resolves the jar in this order:

1. YAML `glm.jar`
2. env `VOTECLF_H2O_JAR`
3. env `H2O_JAR_PATH` (H2O's own hook)
4. `lib/h2o.jar` next to the repo root
5. the jar inside the installed `h2o` pip package

It then starts that jar with `H2OLocalServer.start(...)` and connects to it.

Client and jar versions must match: **3.42.0.1** (pinned in `pyproject.toml`).

Optional: start Java yourself, then fit:

```bat
scripts\start_h2o.bat
```

```text
java -Xmx4g -jar lib/h2o.jar -port 54321 -nthreads 1
```

Then pass `--set glm.reuse_server=true`. By default an existing server is never
used: each model starts its own JVM on a free port and stops it after predicting.

---

## File by file

### Packaging and Java bits

| Path | Role |
|------|------|
| `pyproject.toml` | Name `voteclf-h2o`. Depends on sklearn (SVM) **and** `h2o==3.42.0.1`. |
| `lib/.gitkeep` | Ensures `lib/` exists in a fresh clone. |
| `lib/h2o.jar` | The Java GLM engine. Not committed. |
| `scripts/fetch_h2o_jar.py` | Copy from the pip package's `backend/bin/h2o.jar`, else download the official 3.42.0.1 zip. |
| `scripts/start_h2o.bat` | Windows helper: `java -jar lib/h2o.jar`. |
| `.gitignore` | Ignores `lib/h2o.jar`, `outputs/`, venvs. |

### CLI, config, shared Python

| Path | Role |
|------|------|
| `voteclf/cli.py` | `fit` / `from-xml` / `show-config`. Description string mentions JRE. |
| `voteclf/config.py` | Extra GLM keys: `nthreads`, `port`, `max_mem`, `jar`. |
| `voteclf/xml_import.py` | Same operator scrape. Also reads H2O `reproducible` / thread count when present. |
| `voteclf/data.py` | CSV / Excel. |
| `voteclf/labels.py` | `first_seen` / `sorted` / `listed`; compact 0..K-1 encoding. |
| `voteclf/preprocess/*` | Train-only filter chain. Test is sliced by column name. |
| `voteclf/models/svm.py` | sklearn SVC. |
| `voteclf/models/lvq.py` | GLVQ (numba) + `javarandom.py`. |
| `voteclf/models/vote.py` | Majority vote; ties follow mapping order. |
| `voteclf/engine.py` | `run()`: filters, fits, votes, writes the report. |
| `voteclf/metrics.py` | Accuracy and mean recall/precision. |

### GLM (the Java seam)

| Path | Role |
|------|------|
| `voteclf/models/glm.py` | `resolve_jar` → `H2OLocalServer.start` → `h2o.connect` → `H2OGeneralizedLinearEstimator` (multinomial, L-BFGS). `fit(X, y)` / `predict(X)` so the engine does not know about Frames. |

Do not point `glm.jar` at RapidMiner extension jars (`rmx_h2o-*.jar`). Those are a different product. Only the standalone H2O `h2o.jar` works here.

---

## Runtime flow

```
cli.main
  load_config + apply_set
  engine.run
      load_table train/test
      labels.encode
      preprocess.run_preprocess          # train only
      SVM.fit/predict                    # Python / sklearn
      H2OGLM.fit                         # starts lib/h2o.jar if needed
          H2OLocalServer.start(jar)      # private, free port
          H2OGeneralizedLinearEstimator.train
      H2OGLM.predict                     # REST back to Python
      GLVQModel.fit/predict              # Python / numba
      majority_vote
      H2OGLM.shutdown                    # stops the JVM
      write outputs/
```

---

## Where to change what

| Want | Edit |
|------|------|
| Which jar / port / heap | `glm.jar`, `glm.port`, `glm.max_mem` in YAML or `--set` |
| Default JVM knobs | `voteclf/config.py` → `DEFAULTS["glm"]` |
| GLM hyperparameters | YAML `glm.alpha`, `lambda`, `intercept`, `seed`, `nthreads` |
| How the jar is located | `voteclf/models/glm.py` → `resolve_jar` |
| Fetch URL / version | `scripts/fetch_h2o_jar.py` and `pyproject.toml` together |
| Filters / SVM / LVQ / vote | `voteclf/preprocess/`, `voteclf/models/` |

---

## Tests

```bash
python -m pip install -e ".[dev]"
python scripts/fetch_h2o_jar.py
java -version
python -m pytest tests -q
```

In Docker:

```bash
docker run --rm -v "${PWD}/tests:/app/tests" voteclf-h2o sh -c "pip install -q pytest==8.4.2 && python -m pytest tests -q"
```

`test_demo.py` calls `pytest.importorskip("h2o")` and then `engine.run`, which
needs Java plus `lib/h2o.jar`. `test_xml.py` does not start a JVM.

---

## Do not put in this repo

- RapidMiner Studio, `.rmp`, repository Retrieve, `.rmhdf5table`
- `rmx_h2o-*.jar` from Studio
- Decompiled operator sources

The only Java binary this project is meant to ship (via fetch) is
`lib/h2o.jar` from H2O 3.42.0.1.
