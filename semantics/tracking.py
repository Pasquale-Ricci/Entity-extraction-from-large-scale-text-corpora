"""MLflow + misure di tempo/risorse + seed."""
import os
import random
import time
from contextlib import contextmanager

import mlflow
import numpy as np
import psutil
import torch

from semantics.config import PROJ_ROOT
from semantics.settings import EXPERIMENT_NAME, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_mlflow(experiment: str = EXPERIMENT_NAME) -> None:
    """Store SQLite locale (mlflow.db) + artifact in ./mlartifacts. Override con MLFLOW_TRACKING_URI."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJ_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(PROJ_ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)


@contextmanager
def start_run(run_name: str, approach: str, params: dict | None = None):
    """Apre una run MLflow con tag su approccio e hardware (utile per confrontare tempi)."""
    setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({
            "approach": approach,  # classic-train | classic | llm | hybrid
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        })
        if params:
            mlflow.log_params(params)
        yield


@contextmanager
def measure():
    """Misura tempo (wall clock), picco memoria GPU e RSS. Uso: `with measure() as m: ...`"""
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    stats: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if cuda:
            torch.cuda.synchronize()
        stats["seconds"] = time.perf_counter() - t0
        stats["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
        stats["rss_mb"] = psutil.Process().memory_info().rss / 2**20
