"""Read a process XML and fill a voteclf YAML config.

This does not run RapidMiner. It only copies operator parameters we understand
(correlation, bins, SVM, GLM, LVQ, class names). Data paths stay empty — you
pass CSV/Excel yourself.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from voteclf.config import DEFAULTS, _deep_merge


def config_from_xml(path: str | Path) -> dict:
    root = ET.parse(path).getroot()
    cfg = _deep_merge(DEFAULTS, {})
    seed = _first_param(root, "random_seed")
    if seed is not None:
        cfg["seed"] = int(seed)

    class_map: dict[str, str] = {}
    for operator in root.iter("operator"):
        if operator.get("activated") == "false":
            continue
        cls = operator.get("class") or ""
        params = {
            child.get("key"): child.get("value")
            for child in operator.findall("parameter")
            if child.get("key")
        }
        if cls == "map" and not class_map:
            for lst in operator.findall("list"):
                if lst.get("key") == "value_mappings":
                    for item in lst.findall("parameter"):
                        class_map[str(item.get("key"))] = str(item.get("value") or "").strip()
        elif cls == "remove_correlated_attributes":
            if "correlation" in params:
                cfg["preprocess"]["correlation"] = float(params["correlation"])
        elif cls == "weight_by_uncertainty":
            if "number_of_bins" in params:
                cfg["preprocess"]["uncertainty_bins"] = int(params["number_of_bins"])
        elif cls == "select_by_weights":
            if "weight" in params:
                cfg["preprocess"]["select_weight"] = float(params["weight"])
        elif cls.endswith("feature_quantile_filter"):
            if "percentage" in params:
                cfg["preprocess"]["quantile_percentage"] = float(params["percentage"])
            if "threshold" in params:
                cfg["preprocess"]["quantile_threshold"] = float(params["threshold"])
        elif cls == "support_vector_machine_libsvm":
            _fill_svm(cfg["svm"], params)
        elif "generalized_linear_model" in cls:
            _fill_glm(cfg["glm"], params)
        elif cls.endswith("lvq") or cls == "prules:lvq":
            _fill_lvq(cfg["lvq"], params)

    if class_map:
        cfg["class_map"] = class_map
        cfg["label"] = "Class"
        # Names come from the XML map. Encoding order stays first-seen on train
        # unless you later set class_order: listed in YAML or via --set.
    if seed is not None:
        cfg["lvq"]["seed"] = int(seed)
        cfg["glm"]["seed"] = int(seed)
    return cfg


def _first_param(root: ET.Element, key: str) -> str | None:
    for el in root.iter("parameter"):
        if el.get("key") == key:
            return el.get("value")
    return None


def _fill_svm(dest: dict, params: dict) -> None:
    if "kernel_type" in params:
        dest["kernel"] = params["kernel_type"]
    if "degree" in params:
        dest["degree"] = int(params["degree"])
    if "gamma" in params:
        dest["gamma"] = float(params["gamma"])
    if "C" in params:
        dest["C"] = float(params["C"])
    if "coef0" in params:
        dest["coef0"] = float(params["coef0"])
    if "cache_size" in params:
        dest["cache_size"] = float(params["cache_size"])
    if "epsilon" in params:
        dest["tol"] = float(params["epsilon"])


def _fill_glm(dest: dict, params: dict) -> None:
    if "alpha" in params:
        dest["alpha"] = float(params["alpha"])
    if "lambda" in params:
        dest["lambda"] = float(params["lambda"])
    if "add_intercept" in params:
        dest["intercept"] = params["add_intercept"].lower() == "true"
    if "standardize" in params:
        dest["standardize"] = params["standardize"].lower() == "true"
    if params.get("reproducible", "").lower() == "true":
        dest["nthreads"] = 1
    elif "maximum_number_of_threads" in params:
        dest["nthreads"] = int(params["maximum_number_of_threads"])


def _fill_lvq(dest: dict, params: dict) -> None:
    if "Number of neurons" in params:
        dest["neurons"] = int(params["Number of neurons"])
    if "Iterations" in params:
        dest["iterations"] = int(params["Iterations"])
    if "Alpha" in params:
        dest["alpha"] = float(params["Alpha"])
    measure = params.get("numerical_measure", "")
    if "Euclidean" in measure:
        dest["measure"] = "euclidean"
    elif "Cosine" in measure:
        dest["measure"] = "cosine"
