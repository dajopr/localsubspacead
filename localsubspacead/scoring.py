"""From patch scores to anomaly maps and image scores, in pure torch."""

import torch
import torch.nn.functional as F
from torch import Tensor


def gaussian_blur(x: Tensor, kernel_size: int, sigma: float) -> Tensor:
    """Gaussian smoothing of ``(B, C, H, W)`` maps with reflect padding, as
    ``torchvision.transforms.v2.functional.gaussian_blur`` (and cv2's
    ``BORDER_REFLECT_101``), without torchvision."""
    half = (kernel_size - 1) * 0.5
    t = torch.linspace(-half, half, kernel_size, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (t / sigma).pow(2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    C = x.shape[1]
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).expand(C, 1, -1, -1)
    pad = kernel_size // 2
    return F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), kernel, groups=C)


def upsample_and_blur(
    patch_scores: Tensor,
    size: tuple[int, int],
    sigma: float = 4.0,
    kernel_size: int | None = 3,
) -> Tensor:
    """Anomaly maps ``(B, 1, *size)`` from ``(B, 1, h, w)`` patch scores: bilinear
    upsampling, then Gaussian smoothing.

    The defaults are SubspaceAD's ``cv2.GaussianBlur(map, (3, 3), 4)``, close to a 3x3
    box filter. ``kernel_size=None`` is the full kernel, ``2 * int(4 * sigma + 0.5) + 1``
    (PatchCore's); ``sigma=0`` skips the smoothing. Upsampling and padding match cv2's
    ``INTER_LINEAR`` and ``BORDER_REFLECT_101``.
    """
    anomaly_map = F.interpolate(
        patch_scores, size=size, mode="bilinear", align_corners=False
    )
    if sigma > 0:
        kernel_size = kernel_size or 2 * int(4 * sigma + 0.5) + 1
        anomaly_map = gaussian_blur(anomaly_map, kernel_size, sigma)
    return anomaly_map


def pool_image_score(anomaly_map: Tensor, top_frac: float = 0.01) -> Tensor:
    """Image scores ``(B,)`` from ``(B, ...)`` anomaly maps: the mean of the top
    ``top_frac`` of each map's pixels (at least one). The default 1% is SubspaceAD's
    image score; a ``top_frac`` small enough to keep one pixel is the max."""
    pixel_scores = anomaly_map.flatten(1)
    k = max(1, round(top_frac * pixel_scores.shape[1]))
    return pixel_scores.topk(k, dim=1).values.mean(dim=1)
