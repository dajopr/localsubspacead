"""LocalSubspaceAD: few-shot anomaly detection with a mixture of local PCA subspaces."""

from localsubspacead.data import MVTEC, REALIAD, VISA, FewShotDataModule, MVTecDataset
from localsubspacead.evaluation import AnomalyModule, score
from localsubspacead.experiment import ExperimentConfig, FewShotExperiment, summarize, table
from localsubspacead.extractor import HFViTExtractor
from localsubspacead.lpca import LocalPCA
from localsubspacead.model import LocalSubspaceAD
from localsubspacead.partition import kmeans_partition

__all__ = [
    "MVTEC",
    "REALIAD",
    "VISA",
    "AnomalyModule",
    "ExperimentConfig",
    "FewShotDataModule",
    "FewShotExperiment",
    "HFViTExtractor",
    "LocalPCA",
    "LocalSubspaceAD",
    "MVTecDataset",
    "kmeans_partition",
    "score",
    "summarize",
    "table",
]
