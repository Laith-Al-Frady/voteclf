"""Polynomial SVM (sklearn SVC, LibSVM C-SVC)."""

from sklearn.svm import SVC


def make_svm(cfg: dict) -> SVC:
    p = cfg["svm"]
    return SVC(
        C=float(p["C"]),
        kernel=str(p["kernel"]),
        degree=int(p["degree"]),
        gamma=float(p["gamma"]) if not isinstance(p["gamma"], str) else p["gamma"],
        coef0=float(p["coef0"]),
        tol=float(p["tol"]),
        shrinking=True,
        cache_size=float(p["cache_size"]),
        probability=bool(p.get("probability", False)),
        class_weight=p.get("class_weight"),
    )
