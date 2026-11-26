"""LocalSubspaceAD: few-shot anomaly detection with a mixture of local PCA subspaces."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms.v2.functional import gaussian_blur

from localsubspacead.evaluation import AnomalyModule
from localsubspacead.lpca import LocalPCA
from localsubspacead.partition import kmeans_partition


def upsample_and_blur(
    patch_scores: Tensor, size: tuple[int, int], sigma: float, kernel_size: int
) -> Tensor:
    """Bilinear upsampling, then Gaussian smoothing. SubspaceAD's
    ``cv2.GaussianBlur(map, (3, 3), 4)`` is ``kernel_size=3, sigma=4``, close to a 3x3 box
    filter; upsampling and reflect padding match cv2's ``INTER_LINEAR`` and
    ``BORDER_REFLECT_101``."""
    anomaly_map = F.interpolate(
        patch_scores, size=size, mode="bilinear", align_corners=False
    )
    return gaussian_blur(
        anomaly_map, kernel_size=[kernel_size, kernel_size], sigma=[sigma]
    )


def pool_image_score(anomaly_map: Tensor) -> Tensor:
    """``(B,)`` image scores of ``(B, 1, H, W)`` maps: the mean of the top 1% of pixels."""
    pixel_scores = anomaly_map.flatten(1)
    k = max(1, round(0.01 * pixel_scores.shape[1]))
    return pixel_scores.topk(k, dim=1).values.mean(dim=1)


class LocalSubspaceAD(AnomalyModule):
    """A mixture of local PCA subspaces over the support patches, scored by the squared
    reconstruction residual at the best-fitting component.

    The extractor's features are one or more *states*: one for averaged hidden states
    (DINOv2), several for concatenated ones (DINOv3, ``combine="concat"``), each its own
    channel slice. The support patches are k-means clustered once, on the features of
    state ``cluster_state`` (see `kmeans_partition`), and every state fits its own
    `LocalPCA` on that shared partition, so component k is the same patches at every
    state. ``num_clusters=1`` is one PCA subspace (SubspaceAD).

    The patch score is min_k sum_l r2_lk. The anomaly map is the patch scores upsampled
    and blurred; the image score is the mean of its top 1% of pixels.

    Args:
        extractor: Maps ``(B, 3, H, W)`` to ``(B, h*w, C)`` tokens, with ``patch_size``,
            ``num_states`` and ``hidden_states``, e.g. `localsubspacead.HFViTExtractor`.
        num_clusters: K; capped at N // ``min_patches_per_cluster`` for N support patches.
        tau: Explained variance kept by each component.
        cluster_state: The hidden state the partition is clustered in; needed with
            several states and K > 1.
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
        **kwargs,
    ):
        super().__init__(pro_connectivity=pro_connectivity, **kwargs)
        self.extractor = extractor
        self.patch_size = extractor.patch_size
        self.num_states = extractor.num_states
        self.states = list(extractor.hidden_states) if self.num_states > 1 else ["mean"]
        if self.num_states == 1:
            self.cluster_index = 0
        elif num_clusters == 1:
            self.cluster_index = None
        elif cluster_state in self.states:
            self.cluster_index = self.states.index(cluster_state)
        else:
            raise ValueError(
                f"num_clusters > 1 needs cluster_state, one of {self.states}"
            )
        self.num_clusters = num_clusters
        self.tau = tau
        self.min_patches_per_cluster = min_patches_per_cluster
        self.subspaces = torch.nn.ModuleList(
            LocalPCA(tau) for _ in range(self.num_states)
        )
        self._embeddings: list[Tensor] = []

    def configure_optimizers(self) -> None:
        return None

    def _split(self, x: Tensor) -> tuple[Tensor, ...]:
        return x.chunk(self.num_states, dim=-1)

    @torch.no_grad()
    def training_step(self, batch: dict[str, Any], batch_idx: int, **kwargs):
        # One row per patch. Kept on the CPU: full-shot support patches outgrow the GPU
        self._embeddings.append(self.extractor(batch["image"]).flatten(0, 1).cpu())

    def on_train_epoch_end(self):
        emb = torch.cat(self._embeddings)
        self._embeddings = []
        states = self._split(emb)
        if self.num_clusters == 1:
            clusters = [[s] for s in states]
        else:
            labels = kmeans_partition(
                states[self.cluster_index],
                self.num_clusters,
                self.device,
                self.min_patches_per_cluster,
            )
            components = labels.unique().tolist()
            clusters = [[s[labels == k] for k in components] for s in states]
        for subspace, state_clusters in zip(self.subspaces, clusters):
            subspace.fit(state_clusters, self.device)
        self.log_dict(
            {
                "train/n_components": float(self.subspaces[0].num_components),
                **{
                    f"train/h{h}_q_mean": s.n_dims.float().mean().item()
                    for h, s in zip(self.states, self.subspaces)
                },
            }
        )

    def patch_scores(self, embeddings: Tensor) -> Tensor:
        """(N,) scores of ``(N, C)`` patch features."""
        fused = sum(s.r2(x) for s, x in zip(self.subspaces, self._split(embeddings)))
        return fused.min(dim=0).values

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        B, _, height, width = images.shape
        H, W = height // self.patch_size, width // self.patch_size
        scores = self.patch_scores(self.extractor(images).flatten(0, 1))
        anomaly_map = upsample_and_blur(
            scores.reshape(B, 1, H, W), (height, width), sigma=4.0, kernel_size=3
        )
        return {"pred_score": pool_image_score(anomaly_map), "anomaly_map": anomaly_map}
