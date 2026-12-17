"""H2O multinomial GLM. Starts a private JVM from ``h2o.jar``.

The Python ``h2o`` package is only a client. Training runs inside Java.
Requires a JRE 8+ on PATH. This is not RapidMiner.

Every model gets its own clean server on a free port and stops it afterwards.
Attaching to whatever already listens on 54321 would inherit that server's
thread count, heap and load, and would leave JVMs behind that slow later runs.
"""

from __future__ import annotations

import atexit
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_JAR = REPO_ROOT / "lib" / "h2o.jar"


def resolve_jar(cfg: dict[str, Any]) -> Path:
    """Prefer ``glm.jar``, then env, then ``lib/h2o.jar``, then the pip package's jar."""
    p = cfg.get("glm") or {}
    candidates = [
        p.get("jar"),
        os.environ.get("VOTECLF_H2O_JAR"),
        os.environ.get("H2O_JAR_PATH"),
        BUNDLED_JAR,
        _pip_jar(),
    ]
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw)
        if not path.is_absolute():
            repo_rel = (REPO_ROOT / path).resolve()
            if repo_rel.is_file():
                path = repo_rel
            else:
                path = (Path.cwd() / path).resolve()
        if path.is_file() and path.name.endswith("h2o.jar"):
            return path
    raise FileNotFoundError(
        "h2o.jar not found. Copy H2O 3.42.0.1's h2o.jar to lib/h2o.jar "
        "or run:  python scripts/fetch_h2o_jar.py"
    )


def _pip_jar() -> Path | None:
    """The sdist on PyPI ships the matching h2o.jar inside the package."""
    try:
        import h2o
    except ImportError:
        return None
    return Path(h2o.__file__).resolve().parent / "backend" / "bin" / "h2o.jar"


class H2OGLM:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._model = None
        self._h2o = None
        self._server = None
        self.java_version: str | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "H2OGLM":
        import h2o
        from h2o.estimators.glm import H2OGeneralizedLinearEstimator

        p = self.cfg["glm"]
        self._start(h2o, p)
        train = _frame(h2o, X, y)
        model = H2OGeneralizedLinearEstimator(
            family="multinomial",
            solver="L_BFGS",
            lambda_=float(p["lambda"]),
            alpha=float(p["alpha"]),
            standardize=bool(p.get("standardize", False)),
            intercept=bool(p["intercept"]),
            missing_values_handling="Skip",
            early_stopping=False,
            seed=int(p.get("seed", self.cfg.get("seed", 2001))),
        )
        features = [c for c in train.columns if c != "label"]
        model.train(x=features, y="label", training_frame=train)
        self._model = model
        return self

    def _start(self, h2o, p: dict[str, Any]) -> None:
        self._h2o = h2o
        port = int(p.get("port", 54321))
        if p.get("reuse_server", False):
            h2o.connect(ip="127.0.0.1", port=port, verbose=False)
            return
        from h2o.backend import H2OLocalServer

        # "54321+" = first free port from 54321 upwards, so never an old server.
        self._server = H2OLocalServer.start(
            jar_path=str(resolve_jar(self.cfg)),
            nthreads=int(p.get("nthreads", 1)),
            max_mem_size=_bytes(p.get("max_mem", "4G")),
            port=f"{port}+",
            log_level="WARN",
            bind_to_localhost=True,
            verbose=False,
        )
        atexit.register(self.shutdown)
        h2o.connect(server=self._server, verbose=False)
        h2o.no_progress()
        self.java_version = _java_version()

    def shutdown(self) -> None:
        """Stop the JVM this model started. A reused server is left running."""
        server, h2o = self._server, self._h2o
        self._server = self._h2o = self._model = None
        if server is None:
            return
        atexit.unregister(self.shutdown)
        # Ask H2O to exit first: on Windows ``java.exe`` on PATH can be a
        # launcher whose child JVM survives when only the launcher is killed.
        try:
            h2o.api("POST /3/Shutdown")
            server._process.wait(timeout=15)
        except Exception:
            pass
        server.shutdown()

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None or self._h2o is None:
            raise RuntimeError("H2O GLM is not fitted")
        test = _frame(self._h2o, X, y=None)
        raw = self._model.predict(test).as_data_frame()["predict"].to_numpy()
        return np.asarray(raw, dtype=np.int64)


def _bytes(size: Any) -> int:
    """'4G' / '512M' / plain bytes -> bytes."""
    text = str(size).strip().upper().rstrip("B")
    units = {"M": 1 << 20, "G": 1 << 30}
    if text[-1] in units:
        return int(float(text[:-1]) * units[text[-1]])
    return int(text)


def _java_version() -> str | None:
    """First line of ``java -version`` for the java H2O launches."""
    from h2o.backend import H2OLocalServer

    try:
        done = subprocess.run(
            [H2OLocalServer._find_java(), "-version"], capture_output=True, text=True, timeout=30
        )
        return done.stderr.splitlines()[0].strip()
    except Exception:
        return None


def _frame(h2o, X: np.ndarray, y: np.ndarray | None):
    data = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    if y is not None:
        data["label"] = np.asarray(y, dtype=np.int64)
    # The h2o client sends the table as a CSV file whose line endings depend on the
    # OS (CR CR LF on Windows, CR LF elsewhere). The file size decides how H2O splits
    # the rows, and the split changes the rounding of the GLM: 1-2 test rows on
    # HAR/HAPT. Write the Windows form everywhere, as in the published run.
    h2o.H2OFrame._H2OFrame__fdopen_kwargs = {"encoding": "utf-8", "newline": "\r\n"}
    frame = h2o.H2OFrame(data)
    if y is not None:
        frame["label"] = frame["label"].asfactor()
    return frame


def make_glm(cfg: dict[str, Any]) -> H2OGLM:
    return H2OGLM(cfg)
