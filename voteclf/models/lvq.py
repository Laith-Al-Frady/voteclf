"""Generalized LVQ (GLVQ). Prototypes are picked with a Java-style RNG."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from voteclf.javarandom import JavaRandom

_JAVA_MAX = 1.7976931348623157e308


@njit(cache=True)
def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    total = 0.0
    sum1 = 0.0
    sum2 = 0.0
    for i in range(a.shape[0]):
        v1 = a[i]
        v2 = b[i]
        if v1 == v1 and v2 == v2:
            total += v1 * v2
            sum1 += v1 * v1
            sum2 += v2 * v2
    if sum1 > 0.0 and sum2 > 0.0:
        result = total / (math.sqrt(sum1) * math.sqrt(sum2))
        if result > 1.0:
            result = 1.0
        elif result < -1.0:
            result = -1.0
        return math.acos(result)
    if sum1 == 0.0 and sum2 == 0.0:
        return 0.0
    return math.acos(0.0)


@njit(cache=True)
def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    total = 0.0
    for i in range(a.shape[0]):
        v1 = a[i]
        v2 = b[i]
        if v1 == v1 and v2 == v2:
            d = v1 - v2
            total += d * d
    return math.sqrt(total)


@njit(cache=True)
def _distance(a: np.ndarray, b: np.ndarray, measure: int) -> float:
    if measure == 1:
        return euclidean_distance(a, b)
    return cosine_distance(a, b)


@njit(cache=True)
def _glvq_train(
    X: np.ndarray,
    y: np.ndarray,
    prototypes: np.ndarray,
    proto_labels: np.ndarray,
    alpha: float,
    iterations: int,
    measure: int,
) -> np.ndarray:
    time = 1.0
    n_attr = X.shape[1]
    n_proto = prototypes.shape[0]
    n_rows = X.shape[0]
    for _iteration in range(iterations):
        for row in range(n_rows):
            min_correct = _JAVA_MAX
            min_incorrect = _JAVA_MAX
            i_correct = 0
            i_incorrect = 0
            label = y[row]
            for p in range(n_proto):
                dist = _distance(prototypes[p], X[row], measure)
                proto_label = proto_labels[p]
                if dist < min_correct and label == proto_label:
                    min_correct = dist
                    i_correct = p
                if dist < min_incorrect and label != proto_label:
                    min_incorrect = dist
                    i_incorrect = p
            denom = min_correct + min_incorrect
            mu = (min_correct - min_incorrect) / denom
            cost = 1.0 / (1.0 + math.exp(-mu * time))
            dif = cost * (1.0 - cost)
            factor_correct = min_incorrect / (denom * denom)
            factor_incorrect = min_correct / (denom * denom)
            for a in range(n_attr):
                train_value = X[row, a]
                value_correct = prototypes[i_correct, a]
                value_incorrect = prototypes[i_incorrect, a]
                value_correct += alpha * dif * factor_correct * (train_value - value_correct)
                value_incorrect -= alpha * dif * factor_incorrect * (train_value - value_incorrect)
                prototypes[i_correct, a] = value_correct
                prototypes[i_incorrect, a] = value_incorrect
        time *= 1.1
    return prototypes


@njit(cache=True)
def _glvq_predict(
    X: np.ndarray,
    prototypes: np.ndarray,
    proto_labels: np.ndarray,
    measure: int,
) -> np.ndarray:
    n = X.shape[0]
    out = np.empty(n, dtype=np.float64)
    n_proto = prototypes.shape[0]
    for i in range(n):
        min_dist = _JAVA_MAX
        best = 0
        for p in range(n_proto):
            dist = _distance(prototypes[p], X[i], measure)
            if dist < min_dist:
                min_dist = dist
                best = p
        out[i] = proto_labels[best]
    return out


def stratified_selection(y: np.ndarray, sample_size: int, rng: JavaRandom, n_classes: int) -> np.ndarray:
    n = y.size
    if sample_size > n:
        raise ValueError("lvq.neurons is larger than the training set")
    classes_counter = np.zeros(n_classes, dtype=np.int64)
    for lab in y:
        classes_counter[int(lab)] += 1
    quota = np.zeros(n_classes, dtype=np.int64)
    allocated = 0
    for i in range(n_classes):
        quota[i] = int((float(sample_size) * float(classes_counter[i])) / float(n))
        allocated += int(quota[i])
    while sample_size - allocated > 0:
        j = rng.next_int(n_classes)
        if classes_counter[j] - quota[j] <= 0:
            continue
        quota[j] += 1
        allocated += 1
    selected = np.zeros(n, dtype=bool)
    remaining = quota.copy()
    check_first = np.ones(n_classes, dtype=bool)
    early_stop = n_classes
    for i, lab in enumerate(y):
        current = int(lab)
        if remaining[current] > 0:
            selected[i] = True
            remaining[current] -= 1
        elif check_first[current]:
            check_first[current] = False
            early_stop -= 1
            if early_stop == 0:
                break
    return np.where(selected)[0]


class GLVQModel:
    def __init__(self, cfg: dict) -> None:
        p = cfg["lvq"]
        self.n_prototypes = int(p["neurons"])
        self.iterations = int(p["iterations"])
        self.alpha = float(p["alpha"])
        self.seed = int(p.get("seed", cfg.get("seed", 2001)))
        self.measure = str(p["measure"])
        if self.measure not in ("cosine", "euclidean"):
            raise ValueError("lvq.measure must be cosine or euclidean")
        self.prototypes_: np.ndarray | None = None
        self.prototype_labels_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GLVQModel":
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        n_classes = int(self.classes_.size)
        rng = JavaRandom(self.seed)
        idx = stratified_selection(y_enc, self.n_prototypes, rng, n_classes=n_classes)
        x64 = np.ascontiguousarray(X, dtype=np.float64)
        y64 = np.ascontiguousarray(y_enc, dtype=np.float64)
        prototypes = np.ascontiguousarray(x64[idx], dtype=np.float64)
        proto_labels = np.ascontiguousarray(y64[idx], dtype=np.float64)
        measure_id = 1 if self.measure == "euclidean" else 0
        self.prototypes_ = _glvq_train(
            x64, y64, prototypes, proto_labels, self.alpha, self.iterations, measure_id
        )
        self.prototype_labels_ = proto_labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.prototypes_ is None or self.classes_ is None:
            raise RuntimeError("GLVQ is not fitted")
        x64 = np.ascontiguousarray(X, dtype=np.float64)
        measure_id = 1 if self.measure == "euclidean" else 0
        encoded = _glvq_predict(x64, self.prototypes_, self.prototype_labels_, measure_id).astype(np.int64)
        return self.classes_[encoded]
