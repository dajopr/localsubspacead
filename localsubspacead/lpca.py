"""Mixture of local PCA subspaces, fitted on a given partition and scored by the squared
reconstruction residual. Pure torch: the support patches can stay on the CPU while every
moment is accumulated on the GPU, one chunk at a time."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def chunked_mean(x: Tensor, device: torch.device, chunk_size: int = 65536) -> Tensor:
    """fp64 mean of the rows of ``x``, summed over chunks moved to ``device``."""
    total = torch.zeros(x.shape[1], device=device, dtype=torch.float64)
    for xb in x.split(chunk_size):
        total += xb.to(device).double().sum(dim=0)
    return total / len(x)


def mean_and_cov(
    x: Tensor, device: torch.device, chunk_size: int = 65536
) -> tuple[Tensor, Tensor]:
    """fp32 mean and fp64 unbiased covariance of the rows of ``x``, as ``torch.cov``,
    accumulated in fp64 over chunks moved to ``device``."""
    n, D = x.shape
    mean = chunked_mean(x, device, chunk_size)
    cov = torch.zeros(D, D, device=device, dtype=torch.float64)
    for xb in x.split(chunk_size):
        xc = xb.to(device).double() - mean
        cov += xc.T @ xc
    return mean.float(), cov / (n - 1)


def robust_eigh(covariance: Tensor) -> tuple[Tensor, Tensor]:
    """``torch.linalg.eigh``, retried on the CPU and then with a tiny diagonal jitter:
    cuSOLVER can fail to converge on a rank-deficient covariance (a component of a few
    patches has many repeated zero eigenvalues)."""
    try:
        return torch.linalg.eigh(covariance)
    except torch.linalg.LinAlgError:
        pass
    cpu = covariance.cpu()
    try:
        eigen_vals, eigen_vectors = torch.linalg.eigh(cpu)
    except torch.linalg.LinAlgError:
        jitter = 1e-10 * cpu.diagonal().mean().clamp_min(1e-12)
        eye = torch.eye(len(cpu), dtype=cpu.dtype)
        eigen_vals, eigen_vectors = torch.linalg.eigh(cpu + jitter * eye)
        eigen_vals = eigen_vals - jitter
    return eigen_vals.to(covariance.device), eigen_vectors.to(covariance.device)


def gram_spectrum(x: Tensor, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Mean and covariance spectrum of the rows of ``x`` (n < D) from the n x n Gram
    matrix of the centred rows instead of the D x D covariance: the two share their
    nonzero eigenvalues, and covariance eigenvector u_i = X_c^T v_i / sqrt((n - 1)
    lambda_i). Returns the fp32 mean, the D eigenvalues in descending order (the D - n
    past the Gram's are exactly 0) and the (D, n) eigenvectors of the first n, in fp64 as
    `mean_and_cov`. Directions with lambda ~ 0 get arbitrary vectors, which no tau keeps
    (they explain no variance)."""
    n, D = x.shape
    mean = chunked_mean(x, device)
    xc = x.to(device).double() - mean
    gram_vals, gram_vecs = robust_eigh(xc @ xc.T / (n - 1))
    gram_vals, gram_vecs = gram_vals.flip(0), gram_vecs.flip(1)  # descending
    scale = ((n - 1) * gram_vals).clamp_min(torch.finfo(torch.float64).tiny).rsqrt()
    vectors = (xc.T @ gram_vecs) * scale
    values = torch.cat([gram_vals, gram_vals.new_zeros(D - n)])
    return mean.float(), values, vectors


def tau_rank(eigen_vals: Tensor, tau: float) -> int:
    """The fewest leading directions (eigenvalues descending) explaining a ``tau`` share
    of the variance."""
    cum_sum = eigen_vals.float().cumsum(dim=0)
    return int(torch.searchsorted(cum_sum, tau * cum_sum[-1])) + 1


class LocalPCA(nn.Module):
    """K local PCA subspaces, one per cluster of the partition.

    Component k keeps the q_k leading principal directions of its cluster: the fewest
    explaining a ``tau`` share of its variance. A cluster of n < D patches takes its
    spectrum from the n x n Gram matrix (`gram_spectrum`): the covariance's up to
    rounding, (D / n)^3 cheaper, which is most clusters at K=128 few-shot.

    Buffers: ``mus`` (K, D), ``bases`` (K, D, q_max) zero-padded past each q_k,
    ``n_dims`` (K,).
    """

    # Elements of one (K, chunk, q_max) intermediate of `r2`: 1 GiB in fp32
    CHUNK_ELEMENTS = 2**28

    def __init__(self, tau: float = 0.99):
        super().__init__()
        self.tau = tau
        self.mus: Tensor
        self.bases: Tensor
        self.n_dims: Tensor
        self.register_buffer("mus", torch.empty(0))
        self.register_buffer("bases", torch.empty(0))
        self.register_buffer("n_dims", torch.empty(0, dtype=torch.int))

    @property
    def num_components(self) -> int:
        return len(self.mus)

    def fit(
        self, clusters: list[Tensor], device: torch.device | None = None
    ) -> "LocalPCA":
        """Fits one component per ``(n_k, D)`` tensor of ``clusters``, on ``device``
        (default: the clusters'), one component at a time."""
        mus, bases, n_dims = [], [], []
        for i, x in enumerate(clusters):
            n, D = x.shape
            if n < 2:
                raise ValueError(f"component {i} has {n} patches, a covariance needs 2")
            if n < D:
                mean, eigen_vals, eigen_vectors = gram_spectrum(x, device or x.device)
            else:
                mean, covariance = mean_and_cov(x, device or x.device)
                eigen_vals, eigen_vectors = robust_eigh(covariance)
                eigen_vals, order = torch.sort(eigen_vals, descending=True)
                eigen_vectors = eigen_vectors[:, order]
            # A Gram spectrum has eigenvectors for its first n directions only
            q = min(tau_rank(eigen_vals, self.tau), eigen_vectors.shape[1])
            mus.append(mean)
            bases.append(eigen_vectors[:, :q].float())
            n_dims.append(q)

        q_max = max(n_dims)
        self.mus = torch.stack(mus)
        self.bases = torch.stack([F.pad(b, (0, q_max - b.shape[1])) for b in bases])
        self.n_dims = torch.tensor(n_dims, device=self.mus.device, dtype=torch.int)
        return self

    def project(self, x: Tensor, k: int = 0) -> Tensor:
        """(N, q_k) coordinates of ``x`` in component k's subspace."""
        return (x - self.mus[k]) @ self.bases[k, :, : int(self.n_dims[k])]

    def r2(self, x: Tensor) -> Tensor:
        """(K, N) squared reconstruction residual ||(I - U_k U_k^T)(x - mu_k)||^2 of the
        rows of ``x`` under each component, in row chunks small enough for the GPU."""
        K, _, q_max = self.bases.shape
        chunk = max(64, min(4096, self.CHUNK_ELEMENTS // (K * q_max)))
        return torch.cat([self._r2(xb) for xb in x.split(chunk)], dim=1)

    def _r2(self, x: Tensor) -> Tensor:
        dist_sq = (
            x.pow(2).sum(-1)[None]
            - 2 * self.mus @ x.T
            + self.mus.pow(2).sum(-1)[:, None]
        )
        coeff = (
            torch.einsum("nc,kcd->knd", x, self.bases)
            - torch.einsum("kc,kcd->kd", self.mus, self.bases)[:, None]
        )
        return (dist_sq - coeff.pow(2).sum(-1)).clamp_min(0)
