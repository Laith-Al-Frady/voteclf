from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def main() -> None:
    x, y = make_classification(
        n_samples=90,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_classes=3,
        n_clusters_per_class=1,
        class_sep=1.6,
        random_state=2001,
    )
    cols = [f"f{i}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=cols)
    frame["Class"] = y
    train = frame.iloc[:60].reset_index(drop=True)
    test = frame.iloc[60:].reset_index(drop=True)
    train.to_csv(EX / "demo_train.csv", index=False)
    test.to_csv(EX / "demo_test.csv", index=False)
    print(train.shape, test.shape, np.unique(y, return_counts=True))


if __name__ == "__main__":
    main()
