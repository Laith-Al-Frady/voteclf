# voteclf-h2o

Human activity recognition from tabular features, in two steps:

1. **Select features** on the training data (quantile filter, correlation filter, symmetrical uncertainty).
2. **Classify** with three models, **SVM + H2O GLM + GLVQ**, and take the majority vote.

You can reproduce the published HAR and HAPT results, change any setting, or run it on your own data.

Contents: [Published results](#published-results) ·
[Run with Docker](#1-run-with-docker) ·
[Run without Docker](#2-run-without-docker) ·
[Read the results](#3-read-the-results) ·
[Change settings](#4-change-settings) ·
[Use your own data](#5-use-your-own-data-optional) ·
[What can differ](#what-can-differ-on-another-computer) ·
[Troubleshooting](#troubleshooting)

## Published results

Majority vote on the official UCI test split, with all features and with the selected ones:

| Dataset | | Features | Feature selection (s) | Total prediction (s) | Avg (ms/sample) | Vote accuracy |
|---|---|---:|---:|---:|---:|---:|
| HAR | Original | 561 | - | 2.21 | 0.75 | 96.88% (2855/2947) |
| HAR | Reduced | 245 | 3.62 | 1.30 | 0.44 | **98.13%** (2892/2947) |
| HAPT | Original | 561 | - | 2.96 | 0.93 | 95.45% (3018/3162) |
| HAPT | Reduced | 299 | 4.56 | 1.78 | 0.56 | **96.05%** (3037/3162) |

Times: Intel Core i7-13650HX, Windows 11, one thread, median of 7 passes over the
whole test set after warm-up. They include sending the data to the H2O server.

## 1. Run with Docker

You need [Docker](https://docs.docker.com/get-docker/), an internet connection and
6 GB of RAM for Docker. Python, Java and all libraries are inside the image.

```bash
git clone https://github.com/Laith-Al-Frady/voteclf-h2o.git
cd voteclf-h2o
docker build -t voteclf-h2o .
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o
```

That is all. **You do not prepare any data file.** The last command:

1. downloads HAR and HAPT directly from UCI and checks them;
2. selects the features and trains SVM, GLM and LVQ;
3. prints the accuracy of every model;
4. prints the results table, your run next to the published one.

This is the real output of that command in Docker:

**Accuracy of this run**

| Dataset | | Features | SVM | GLM | LVQ | **Vote** |
|---|---|---:|---:|---:|---:|---:|
| HAR | Original | 561 | 96.30% (2838/2947) | 96.17% (2834/2947) | 82.63% (2435/2947) | 96.88% (2855/2947) |
| HAR | Reduced | 245 | 96.95% (2857/2947) | 96.54% (2845/2947) | 88.94% (2621/2947) | 98.13% (2892/2947) |
| HAPT | Original | 561 | 95.86% (3031/3162) | 94.53% (2989/3162) | 86.72% (2742/3162) | 95.45% (3018/3162) |
| HAPT | Reduced | 299 | 95.73% (3027/3162) | 95.00% (3004/3162) | 89.06% (2816/3162) | 96.05% (3037/3162) |

**Results table**

| Dataset | | Source | Features | FS time (s) | Total prediction time (s) | Avg (ms/sample) | Vote |
|---|---|---|---:|---:|---:|---:|---:|
| HAR | Original | This run | 561 | - | 2.34 | 0.79 | 96.88% (2855/2947) |
| HAR | Original | Published | 561 | - | 2.21 | 0.75 | 96.88% (2855/2947) |
| HAR | Reduced | This run | 245 | 3.80 | 1.30 | 0.44 | 98.13% (2892/2947) |
| HAR | Reduced | Published | 245 | 3.62 | 1.30 | 0.44 | 98.13% (2892/2947) |
| HAPT | Original | This run | 561 | - | 3.23 | 1.02 | 95.45% (3018/3162) |
| HAPT | Original | Published | 561 | - | 2.96 | 0.93 | 95.45% (3018/3162) |
| HAPT | Reduced | This run | 299 | 4.72 | 2.00 | 0.63 | 96.05% (3037/3162) |
| HAPT | Reduced | Published | 299 | 4.56 | 1.78 | 0.56 | 96.05% (3037/3162) |

```text
HAR original: EXACT - features 561 (published 561), vote 2855 (published 2855)
HAR reduced: EXACT - features 245 (published 245), vote 2892 (published 2892)
HAPT original: EXACT - features 561 (published 561), vote 3018 (published 3018)
HAPT reduced: EXACT - features 299 (published 299), vote 3037 (published 3037)

Times depend on the processor, so they are shown but not checked.
Saved in outputs/RESULTS.md

All results match the published table.
```

**How long it takes** (measured on an i7-13650HX; depends on your processor and internet):

| Step | Time |
|---|---|
| `docker build`, first time only | about 13 minutes on a slow connection |
| First run, with the UCI download | about 7 minutes |
| Later runs, HAR + HAPT | about 6 minutes |

Most of it is training: each dataset is trained twice, with all features and with the
selected ones. The seconds in the tables are prediction time only, not training.

The two `-v` options keep the data and the results in your folder after the container stops.

Every command below is given twice, for Python and for Docker. Use one of them. Run the
Docker form from the `voteclf-h2o` folder, after `docker build`.

## 2. Run without Docker

You need **Python 3.13** and **Java 25** (for example [Temurin](https://adoptium.net)).
Check them with `python --version` and `java -version`.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python scripts/reproduce.py
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python scripts/reproduce.py
```

`h2o.jar` is not in this repository. It is installed automatically with the `h2o` package.

## 3. Read the results

Both datasets together, with the final tables saved in **`outputs/RESULTS.md`**:

Python:

```bash
python scripts/reproduce.py
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python scripts/reproduce.py
```

To run one dataset only, there are two commands. Both download the data from UCI if it is
missing, and train from the beginning every time.

| Command | Use it to | Main output |
|---|---|---|
| `bench` | compare all features with the selected ones, with accuracy and time | `bench.md` (the tables), `bench.yaml` (details) |
| `fit` | train once on the selected features and see every prediction | files below |

Python:

```bash
python -m voteclf bench -c examples/har.yaml --check --out outputs/bench_har
python -m voteclf fit -c examples/har.yaml --out outputs/har
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf bench -c examples/har.yaml --check --out outputs/bench_har
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/har.yaml --out outputs/har
```

For HAPT, write `hapt` instead of `har`.

`--check` compares with the published numbers: `EXACT` is identical, `OK within +/-2`
is a rounding difference of at most 2 test rows, `MISMATCH` is a different result.

Files written by `fit`:

| File | Content |
|---|---|
| `report.yaml` | accuracy, recall and precision of each model and of the vote; feature counts; times; versions |
| `predictions.csv` | true class and the prediction of each model, one line per test row |
| `selected_features.csv` | the features that were kept |
| `feature_weights.csv` | the uncertainty weight of each feature |

In `report.yaml`, `weighted_mean_recall` is the recall averaged over classes with equal
weight. Look at it together with accuracy when some classes are rare, as in HAPT.

## 4. Change settings

### The YAML files

Each experiment is described by one text file. The code is the same for all of them.

| File | Experiment |
|---|---|
| `examples/har.yaml` | HAR: 6 activities, the published settings |
| `examples/hapt.yaml` | HAPT: 12 activities (6 plus 6 transitions such as sit-to-stand), the published settings |
| `examples/aal.yaml` | AAL: a third dataset, 6 activities |
| `examples/demo.yaml` | tiny made-up data for a quick test |

The parts of a file, in order (every line of `har.yaml` and `hapt.yaml` has a comment):

| Part | Controls |
|---|---|
| `seed`, `label`, `class_order`, `class_map` | random seed, name of the class column, class order and display names |
| `data` | which dataset is loaded |
| `preprocess` | feature selection |
| `svm`, `glm`, `lvq` | the three models |
| `expected` | the published result, used only by `bench --check`. It does not affect training |

HAR and HAPT differ in `class_map`, `data`, `preprocess.quantile_threshold`,
`svm.degree`, `lvq.neurons`, `lvq.alpha` and `expected`.

### Way 1: edit a copy of the file

Keep `har.yaml` as it is, because it reproduces the published numbers.

1. Copy `examples/har.yaml` to `data/my.yaml`.
2. Open `data/my.yaml` in any text editor and change the value after the colon, for example
   `neurons: 85` to `neurons: 40`. Keep the spaces at the start of the line.
3. Delete the `expected:` part at the end; those numbers belong to the original settings.
4. Run it:

Python:

```bash
python -m voteclf bench -c data/my.yaml --out outputs/my
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf bench -c data/my.yaml --out outputs/my
```

### Way 2: change a value in the command

Add `--set name=value`, as many times as you need. No file is edited:

Python:

```bash
python -m voteclf bench -c examples/har.yaml --set lvq.neurons=40 --set preprocess.correlation=0.95 --out outputs/har_trial
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf bench -c examples/har.yaml --set lvq.neurons=40 --set preprocess.correlation=0.95 --out outputs/har_trial
```

This example keeps 156 features instead of 245 and gives 96.61% (2847/2947) instead of 98.13%.

The name is the part, a dot, and the setting: `neurons` inside `lvq` is `lvq.neurons`.

### What the settings mean

| Setting | HAR | HAPT | Meaning |
|---|---:|---:|---|
| `preprocess.quantile_threshold` | 0.0 | -0.25 | value a feature must reach ... |
| `preprocess.quantile_percentage` | 0.02 | 0.02 | ... in at least this share of rows. Higher = fewer features |
| `preprocess.correlation` | 0.99 | 0.99 | drop one of two features correlated this much. Lower = fewer features |
| `preprocess.uncertainty_bins` | 3 | 3 | bins used to weight features |
| `preprocess.select_weight` | 0.03 | 0.03 | minimum feature weight, 0 to 1. Higher = fewer features |
| `svm.kernel` | poly | poly | `poly`, `rbf`, `linear` |
| `svm.degree`, `svm.gamma`, `svm.C` | 6, 0.2, 128 | 3, 0.2, 128 | SVM shape and penalty |
| `glm.alpha` | 0.2 | 0.2 | 0 = ridge, 1 = lasso |
| `glm.lambda` | 1e-5 | 1e-5 | regularization strength |
| `lvq.neurons` | 85 | 50 | number of prototypes |
| `lvq.iterations`, `lvq.alpha` | 30, 0.2 | 30, 0.1 | passes over the data, learning rate |
| `lvq.measure` | cosine | cosine | `cosine` or `euclidean` |

More switches:

- Skip or reorder filters: `--set preprocess.order=correlation,uncertainty`
- Change the voting models (`fit` only): `--set glm.enabled=false`, `--set lvq.enabled=false`, `--set rf.enabled=true`

See the final settings without training:

Python:

```bash
python -m voteclf show-config -c examples/har.yaml --set lvq.neurons=40
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf show-config -c examples/har.yaml --set lvq.neurons=40
```

> These commands score on the test set. If you try many settings and keep the best test
> score, that score is too optimistic. Choose settings with a validation split made from
> the training data, and use the test set once at the end.

## 5. Use your own data (optional)

Skip this part if you only want the HAR and HAPT results; those download by themselves.
For other data, prepare two files, `train.csv` and `test.csv` (`.xlsx` also works):

- one row per sample, numeric features, no empty cells;
- the same column names in both files;
- a column named `Class` with the label, as numbers or text. For another name add `--set label=your_column`.

```text
f1,f2,f3,Class
0.12,-0.40,0.88,walking
0.10,-0.35,0.91,sitting
```

Put them in `data/mydata/` and run:

Python:

```bash
python -m voteclf fit -c examples/har.yaml --train data/mydata/train.csv --test data/mydata/test.csv --out outputs/mydata
python -m voteclf bench -c examples/har.yaml --train data/mydata/train.csv --test data/mydata/test.csv --out outputs/mydata_bench
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/har.yaml --train data/mydata/train.csv --test data/mydata/test.csv --out outputs/mydata
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf bench -c examples/har.yaml --train data/mydata/train.csv --test data/mydata/test.csv --out outputs/mydata_bench
```

Feature selection and all models are trained again on your files; `har.yaml` only supplies
the settings. Those settings were chosen for HAR, so expect to adjust them. `lvq.neurons`
must not be larger than the number of training rows. If your labels are the numbers 1 to 6, the reports
show them with HAR's activity names; edit `class_map` in your copy of the YAML file.

## What can differ on another computer

| | Same everywhere? | Why |
|---|---|---|
| Feature counts, accuracy | Yes, with the pinned versions: identical on Windows 11 and in Docker (Linux) | a different **Java version** can change the GLM slightly; `--check` allows 2 rows |
| Seconds | **No** | they measure the processor. Compare Original with Reduced on the same computer |

`bench` warns when its timings are noisy. On processors with fast and efficient cores,
Windows can move the program between them, which made the same step 2.7 times slower in our
tests. Without Docker, keep it on the fast cores like this (`FFF` = logical CPUs 0-11, adjust to your processor). Docker
has no such control on Windows:

```powershell
cmd /c "start /affinity FFF /b /wait python scripts\reproduce.py"
```

Every report lists the CPU, OS, Java and library versions under `environment`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot find Java` | install Java 25 and reopen the terminal |
| Docker stops with `Killed` or out of memory | give Docker at least 6 GB of RAM |
| Out of memory on large data | `--set glm.max_mem=8G` |
| UCI download fails | run the command again; valid files are not downloaded twice |
| `MISMATCH` | compare `environment` in `bench.yaml` with Java 25 and `requirements.lock` |
| `lvq.neurons is larger than the training set` | small data: use a lower value, for example `--set lvq.neurons=20` |
| `labels not in class order` | the test file has a class that is not in the train file |
| `test table is missing selected features` | column names differ between train and test |

## More

- [DEVELOPER.md](DEVELOPER.md): code structure and H2O server details
- [data/README.md](data/README.md): where the datasets are stored, and the third one, AAL (`examples/aal.yaml`)

Quick test without any download:

Python:

```bash
python -m voteclf fit -c examples/demo.yaml --out outputs/demo
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/demo.yaml --out outputs/demo
```

Import settings from a RapidMiner process file (put `process.xml` in the `data` folder):

Python:

```bash
python -m voteclf from-xml data/process.xml -o data/my.yaml
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf from-xml data/process.xml -o data/my.yaml
```

## License

MIT. H2O is a separate product under Apache-2.0. The datasets belong to their authors; see their UCI pages.
