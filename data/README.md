# Official UCI downloads

HAR and HAPT are downloaded here automatically by the first command that needs them.
To do it by hand, or for AAL:

Unzip each archive under `data/uci-data/` (folder names can stay as UCI publishes them).

## HAR — human+activity+recognition+using+smartphones

The unzipped tree must contain `train/X_train.txt` (often inside `UCI HAR Dataset/`).

Python:

```bash
python -m voteclf fit -c examples/har.yaml --out outputs/har
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/har.yaml --out outputs/har
```

Or:

Python:

```bash
python -m voteclf fit -c examples/har.yaml --uci data/uci-data/human+activity+recognition+using+smartphones --out outputs/har
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/har.yaml --uci data/uci-data/human+activity+recognition+using+smartphones --out outputs/har
```

Expect 7352 train rows, 2947 test rows, 6 classes.

## HAPT — smartphone+based+recognition+of+human+activities+and+postural+transitions

The unzipped tree must contain `Train/X_train.txt` and `Test/X_test.txt`.

Python:

```bash
python -m voteclf fit -c examples/hapt.yaml --out outputs/hapt
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/hapt.yaml --out outputs/hapt
```

Expect 7767 train rows, 3162 test rows, 12 classes.

CSV/Excel still work: `--train file.csv --test file.csv`.

## AAL — smartphone+dataset+for+human+activity+recognition+har+in+ambient+assisted+living+aal

UCI dataset 364. The unzipped tree must contain `final_X_train.txt` and `final_y_train.txt` (often inside `dataset_uci/`). This is a third experiment; do not reuse `examples/har.yaml` or `examples/hapt.yaml`.

Python:

```bash
python -m voteclf fit -c examples/aal.yaml --out outputs/aal --set glm.port=54355
```

Docker:

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/outputs:/app/outputs" voteclf-h2o python -m voteclf fit -c examples/aal.yaml --out outputs/aal --set glm.port=54355
```

Expect 4252 train rows, 1492 test rows, 6 classes (Walking … Laying). Process XML: `examples/Process1 UCI-HAR-AAL.xml`.

`examples/aal.yaml` uses the same operators as `examples/Process1 UCI-HAR-AAL.xml` (filters + SVM + H2O GLM + GLVQ + majority vote). Only YAML numbers change.
