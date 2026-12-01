"""LocalSubspaceAD as a plain torch module: fit on support images, score test images. No
Lightning; `localsubspacead.model.LocalSubspaceAD` wraps it for the experiments."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from localsubspacead.lpca import LocalPCA
from localsubspacead.partition import Backend, kmeans_partition
from localsubspacead.scoring import pool_image_score, upsample_and_blur


class LocalSubspaceDetector(nn.Module):
    """A mixture of local PCA subspaces over the support patches, scored by the squared
    reconstruction residual at the best-fitting component.

    The extractor's features are one or more *states*: one for averaged hidden states
    (DINOv2), several for concatenated ones (DINOv3), each its own channel slice. The
    support patches are k-means clustered once, on the features of state
    ``cluster_state`` (see `kmeans_partition`), and every state fits its own `LocalPCA`
    on that shared partition, so component k is the same patches at every state.
    ``num_clusters=1`` is one PCA subspace (SubspaceAD).

    The patch score is min_k sum_l r2_lk. The anomaly map is the patch scores upsampled
    and blurred; the image score is the mean of its top ``top_frac`` of pixels.

        detector = LocalSubspaceDetector(extractor).fit(support_images)  # or batches
        out = detector(test_images)  # {"pred_score": (B,), "anomaly_map": (B, 1, H, W)}

    Args:
        extractor: Maps ``(B, 3, H, W)`` to ``(B, h*w, C)`` tokens, with ``patch_size``,
            ``num_states`` and ``hidden_states``, e.g. `localsubspacead.HFViTExtractor`.
        num_clusters: K; capped at N // ``min_patches_per_cluster`` for N support patches.
        tau: Explained variance kept by each component.
        cluster_state: The hidden state the partition is clustered in; needed with
            several states and K > 1.
        kmeans_backend: ``"torch"`` or ``"cuml"`` (needs the ``cuml`` extra), see
            `kmeans_partition`.
        top_frac: Share of the anomaly map's pixels averaged into the image score.
    """

    def __init__(
        self,
        extractor: nn.Module,
        num_clusters: int = 128,
        tau: float = 0.99,
        cluster_state: int | None = None,
        min_patches_per_cluster: int = 20,
        kmeans_backend: Backend = "torch",
        top_frac: float = 0.01,
    ):
        super().__init__()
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
        self.kmeans_backend = kmeans_backend
        self.top_frac = top_frac
        self.subspaces = nn.ModuleList(LocalPCA(tau) for _ in range(self.num_states))

    @property
    def device(self) -> torch.device:
        param = next(self.extractor.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    def _split(self, x: Tensor) -> tuple[Tensor, ...]:
        return x.chunk(self.num_states, dim=-1)

    @torch.no_grad()
    def embed(self, images: Tensor) -> Tensor:
        """``(B * h * w, C)`` patch features of ``(B, 3, H, W)`` images, on the CPU: full-shot
        support patches outgrow the GPU."""
        return self.extractor(images.to(self.device)).flatten(0, 1).cpu()

    @torch.no_grad()
    def fit(
        self, support: Tensor | Iterable[Tensor], device: torch.device | None = None
    ) -> "LocalSubspaceDetector":
        """Fits on ``(B, 3, H, W)`` support images, or an iterable of such batches."""
        batches = [support] if isinstance(support, Tensor) else support
        return self.fit_embeddings(torch.cat([self.embed(b) for b in batches]), device)

    @torch.no_grad()
    def fit_embeddings(
        self, embeddings: Tensor, device: torch.device | None = None
    ) -> "LocalSubspaceDetector":
        """Fits on ``(N, C)`` support patch features (any device), on ``device``
        (default: the extractor's)."""
        device = device or self.device
        states = self._split(embeddings)
        if self.num_clusters == 1:
            clusters = [[s] for s in states]
        else:
            labels = kmeans_partition(
                states[self.cluster_index],
                self.num_clusters,
                device,
                self.min_patches_per_cluster,
                self.kmeans_backend,
            )
            components = labels.unique().tolist()
            clusters = [[s[labels == k] for k in components] for s in states]
        for subspace, state_clusters in zip(self.subspaces, clusters):
            subspace.fit(state_clusters, device)
        return self

    def fit_stats(self) -> dict[str, float]:
        """Number of components and mean subspace dimension per state."""
        return {
            "n_components": float(self.subspaces[0].num_components),
            **{
                f"h{h}_q_mean": s.n_dims.float().mean().item()
                for h, s in zip(self.states, self.subspaces)
            },
        }

    def patch_scores(self, embeddings: Tensor) -> Tensor:
        """(N,) scores of ``(N, C)`` patch features."""
        fused = sum(s.r2(x) for s, x in zip(self.subspaces, self._split(embeddings)))
        return fused.min(dim=0).values

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        """``pred_score`` (B,) and ``anomaly_map`` (B, 1, H, W) of ``(B, 3, H, W)`` images."""
        B, _, height, width = images.shape
        H, W = height // self.patch_size, width // self.patch_size
        scores = self.patch_scores(self.extractor(images.to(self.device)).flatten(0, 1))
        anomaly_map = upsample_and_blur(
            scores.reshape(B, 1, H, W), (height, width), sigma=4.0, kernel_size=3
        )
        return {
            "pred_score": pool_image_score(anomaly_map, self.top_frac),
            "anomaly_map": anomaly_map,
        }
