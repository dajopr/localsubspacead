"""The partition LocalSubspaceAD fits its components on: k-means of the support patches'
features, in torch or, if asked for, in cuML (imported only then)."""

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

Backend = Literal["torch", "cuml"]


def kmeans(
    x: Tensor, k: int, iters: int = 50, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """k-means++ initialisation and Lloyd iterations on the rows of ``x``, on its device.
    Returns the (N,) labels and the (k, D) centers. An empty cluster keeps its center."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    centers = x[torch.randint(len(x), (1,), generator=g, device=x.device)]
    d2 = torch.cdist(x, centers).pow(2).squeeze(1)
    for _ in range(1, k):
        idx = torch.multinomial(d2 / d2.sum(), 1, generator=g)
        centers = torch.cat([centers, x[idx]])
        d2 = torch.minimum(d2, torch.cdist(x, x[idx]).pow(2).squeeze(1))
    for _ in range(iters):
        labels = torch.cdist(x, centers).argmin(1)
        # one_hot @ x rather than index_add_, which is nondeterministic on CUDA
        sums = F.one_hot(labels, k).to(x.dtype).T @ x
        counts = torch.bincount(labels, minlength=k)
        new = torch.where(
            (counts == 0)[:, None], centers, sums / counts.clamp_min(1)[:, None]
        )
        if torch.allclose(new, centers):
            break
        centers = new
    return torch.cdist(x, centers).argmin(1), centers


def cuml_kmeans(x: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """`kmeans` in cuML, on the GPU ``x`` is on. Needs the ``cuml`` extra."""
    try:
        import cupy as cp
        from cuml.cluster import KMeans
    except ImportError as e:
        raise ImportError(
            "backend='cuml' needs cuML: install localsubspacead[cuml]"
        ) from e
    km = KMeans(n_clusters=k)
    km.fit(cp.from_dlpack(x))
    return torch.from_dlpack(km.labels_).long(), torch.from_dlpack(km.cluster_centers_)


def merge_small_clusters(centers: Tensor, labels: Tensor, min_size: int) -> Tensor:
    """Map from cluster index to the index it is merged into: every cluster with fewer
    than ``min_size`` labels goes to the nearest center (Euclidean) of a cluster that
    has enough, every other cluster to itself."""
    counts = torch.bincount(labels, minlength=len(centers))
    keep = (counts >= min_size).nonzero().squeeze(1)
    remap = torch.arange(len(centers))
    small = (counts < min_size).nonzero().squeeze(1)
    if len(small):
        nearest = torch.cdist(centers[small].double(), centers[keep].double()).argmin(1)
        remap[small] = keep[nearest]
    return remap


def kmeans_partition(
    x: Tensor,
    num_clusters: int,
    device: torch.device,
    min_patches_per_cluster: int = 20,
    backend: Backend = "torch",
) -> Tensor:
    """(N,) cluster labels on the CPU of the rows of ``x`` (on any device).

    k-means clusters the rows of ``x`` on ``device`` into at most
    N // min_patches_per_cluster clusters: a component of a few patches keeps all its
    directions and leaves no residual. Clusters of fewer than 2 patches, which have no
    covariance, are folded into the nearest other center. Labels are not renumbered: some
    indices may be unused.

    ``backend`` is ``"torch"`` (`kmeans`) or ``"cuml"`` (`cuml_kmeans`, a CUDA ``device``
    only; the published results). The two give different partitions.
    """
    features = x.to(device=device, dtype=torch.float32).contiguous()
    k = min(num_clusters, max(1, len(x) // min_patches_per_cluster))
    if backend == "torch":
        labels, centers = kmeans(features, k)
    elif backend == "cuml":
        labels, centers = cuml_kmeans(features, k)
    else:
        raise ValueError(f"backend must be 'torch' or 'cuml', got {backend!r}")
    labels, centers = labels.cpu(), centers.cpu()
    return merge_small_clusters(centers, labels, min_size=2)[labels]
