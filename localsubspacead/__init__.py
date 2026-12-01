"""LocalSubspaceAD: few-shot anomaly detection with a mixture of local PCA subspaces.

The core needs only torch: `LocalSubspaceDetector` (the model as a plain torch module), the
subspaces, the partition and the scoring helpers. The experiment API (`LocalSubspaceAD` as
a Lightning module, the datasets, the extractor, the evaluation and the experiment grid)
needs the ``experiments`` extra and is imported on first use.
"""

import importlib
from typing import TYPE_CHECKING

from localsubspacead.detector import LocalSubspaceDetector
from localsubspacead.lpca import LocalPCA
from localsubspacead.partition import kmeans_partition
from localsubspacead.scoring import pool_image_score, upsample_and_blur

if TYPE_CHECKING:
    from localsubspacead.data import MVTEC, REALIAD, VISA, FewShotDataModule, MVTecDataset
    from localsubspacead.evaluation import AnomalyModule, score
    from localsubspacead.experiment import (
        ExperimentConfig,
        FewShotExperiment,
        summarize,
        table,
    )
    from localsubspacead.extractor import HFViTExtractor
    from localsubspacead.model import LocalSubspaceAD

# Imported on first use: name -> module
_LAZY = {
    "MVTEC": "data",
    "REALIAD": "data",
    "VISA": "data",
    "FewShotDataModule": "data",
    "MVTecDataset": "data",
    "AnomalyModule": "evaluation",
    "score": "evaluation",
    "ExperimentConfig": "experiment",
    "FewShotExperiment": "experiment",
    "summarize": "experiment",
    "table": "experiment",
    "HFViTExtractor": "extractor",
    "LocalSubspaceAD": "model",
}

__all__ = [
    "LocalPCA",
    "LocalSubspaceDetector",
    "kmeans_partition",
    "pool_image_score",
    "upsample_and_blur",
    *_LAZY,
]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(f"localsubspacead.{_LAZY[name]}")
    except ImportError as e:
        raise ImportError(
            f"localsubspacead.{name} needs the experiments extra: "
            "install localsubspacead[experiments]"
        ) from e
    return getattr(module, name)
