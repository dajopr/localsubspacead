"""The partition LocalSubspaceAD fits its components on: k-means (cuML, on the GPU) of the
support patches' features."""

import cupy as cp
import torch
from cuml.cluster import KMeans
from torch import Tensor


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
) -> Tensor:
    """(N,) cluster labels on the CPU of the rows of ``x`` (on any device).

    k-means clusters the rows of ``x`` into at most N // min_patches_per_cluster
    clusters: a component of a few patches keeps all its directions and leaves no
    residual. Clusters of fewer than 2 patches, which have no covariance, are folded
    into the nearest other center. Labels are not renumbered: some indices may be unused.
    """
    features = x.to(device=device, dtype=torch.float32).contiguous()
    km = KMeans(n_clusters=min(num_clusters, max(1, len(x) // min_patches_per_cluster)))
    km.fit(cp.from_dlpack(features))
    labels = torch.from_dlpack(km.labels_).long().cpu()
    centers = torch.from_dlpack(km.cluster_centers_).cpu()
    return merge_small_clusters(centers, labels, min_size=2)[labels]
