"""LocalSubspaceAD as an `AnomalyModule`, for the experiments: a Lightning wrapper around
`LocalSubspaceDetector`. Needs the ``experiments`` extra."""

from typing import Any

import torch
from torch import Tensor

from localsubspacead.detector import LocalSubspaceDetector
from localsubspacead.evaluation import AnomalyModule
from localsubspacead.partition import Backend


class LocalSubspaceAD(AnomalyModule):
    """`LocalSubspaceDetector` fitted in one Lightning epoch without an optimizer:
    ``training_step`` collects the support patches, ``on_train_epoch_end`` fits.

    Args:
        extractor, num_clusters, tau, cluster_state, min_patches_per_cluster: See
            `LocalSubspaceDetector`.
        kmeans_backend: ``"cuml"`` (the published results; needs the ``cuml`` extra) or
            ``"torch"``, see `kmeans_partition`.
        **kwargs: Passed to `AnomalyModule`.
    """

    def __init__(
        self,
        extractor,
        num_clusters: int = 128,
        tau: float = 0.99,
        cluster_state: int | None = None,
        min_patches_per_cluster: int = 20,
        pro_connectivity: int = 8,
        kmeans_backend: Backend = "cuml",
        **kwargs,
    ):
        super().__init__(pro_connectivity=pro_connectivity, **kwargs)
        self.detector = LocalSubspaceDetector(
            extractor,
            num_clusters,
            tau,
            cluster_state,
            min_patches_per_cluster,
            kmeans_backend,
        )
        self._embeddings: list[Tensor] = []

    @property
    def extractor(self):
        return self.detector.extractor

    def configure_optimizers(self) -> None:
        return None

    @torch.no_grad()
    def training_step(self, batch: dict[str, Any], batch_idx: int, **kwargs):
        self._embeddings.append(self.detector.embed(batch["image"]))

    def on_train_epoch_end(self):
        emb = torch.cat(self._embeddings)
        self._embeddings = []
        self.detector.fit_embeddings(emb, self.device)
        self.log_dict({f"train/{k}": v for k, v in self.detector.fit_stats().items()})

    def patch_scores(self, embeddings: Tensor) -> Tensor:
        """(N,) scores of ``(N, C)`` patch features."""
        return self.detector.patch_scores(embeddings)

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        return self.detector(images)
