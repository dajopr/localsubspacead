"""Predictions collected over a test split, and their metrics per category and defect type.

`AnomalyModule` is a ``LightningModule`` whose ``test_step`` collects every batch; at the
end of the epoch the predictions are scored (`score`) and kept as ``test_result``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from localsubspacead.metrics import (
    DEFAULT_FPR_LIMIT,
    DEFAULT_N_BINS,
    build_pixel_histograms,
    image_aupr,
    image_auroc,
    image_f1_max,
    pixel_f1_max,
    pixel_metrics,
    region_structure,
)

METRICS = ("image_auroc", "image_aupr", "pixel_auroc", "pixel_aupr", "aupro")
# F1 at the best threshold on the test set itself, with ``best_f1``
BEST_F1_METRICS = ("image_f1_max", "pixel_f1_max")


@dataclass
class Predictions:
    """Everything a detector produced on a test split, aligned by row."""

    labels: np.ndarray  # (N,) int: 0 good, 1 anomalous
    image_scores: np.ndarray  # (N,) float64
    masks: np.ndarray  # (N, H, W) uint8
    anomaly_maps: np.ndarray  # (N, H, W) float32
    categories: np.ndarray  # (N,) str
    defect_types: np.ndarray  # (N,) str
    image_paths: np.ndarray  # (N,) str

    def __len__(self) -> int:
        return len(self.labels)

    def scores_frame(self) -> pd.DataFrame:
        """Per-image scores, without the maps."""
        return pd.DataFrame(
            {
                "image_path": self.image_paths,
                "category": self.categories,
                "defect_type": self.defect_types,
                "label": self.labels,
                "image_score": self.image_scores,
            }
        )


@dataclass
class EvalResult:
    metrics: pd.DataFrame  # one row per (category, defect_type), "all" first
    predictions: Predictions


def _as_maps(anomaly_map: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """``(B, 1, h, w)`` maps as float32 ``(B, *size)``."""
    anomaly_map = anomaly_map.detach().float()
    if tuple(anomaly_map.shape[-2:]) != tuple(size):
        anomaly_map = F.interpolate(anomaly_map, size=size, mode="bilinear", align_corners=False)
    return anomaly_map[:, 0].cpu().numpy()


@dataclass
class PredictionCollector:
    """Accumulates batches and their outputs on the CPU until `finish`; anomaly maps are
    resized to the mask resolution when they differ."""

    _parts: dict[str, list] = field(default_factory=dict)

    def add(self, batch: dict[str, Any], output: dict[str, torch.Tensor]) -> None:
        masks = batch["mask"][:, 0]
        part = {
            "labels": torch.as_tensor(batch["label"]).cpu().numpy().astype(np.int64),
            "image_scores": output["pred_score"].detach().double().reshape(-1).cpu().numpy(),
            "masks": (masks > 0).to(torch.uint8).cpu().numpy(),
            "anomaly_maps": _as_maps(output["anomaly_map"], tuple(masks.shape[-2:])),
            "categories": np.asarray(batch["category"]),
            "defect_types": np.asarray(batch["defect_type"]),
            "image_paths": np.asarray(batch["image_path"]),
        }
        for key, value in part.items():
            self._parts.setdefault(key, []).append(value)

    def finish(self) -> Predictions:
        if not self._parts:
            raise ValueError("no batches were collected")
        predictions = Predictions(
            **{key: np.concatenate(parts) for key, parts in self._parts.items()}
        )
        self._parts = {}
        return predictions


def score(
    predictions: Predictions,
    *,
    per_defect: bool = True,
    n_bins: int = DEFAULT_N_BINS,
    fpr_limit: float = DEFAULT_FPR_LIMIT,
    pro_connectivity: int = 8,
    best_f1: bool = False,
    device: torch.device | str | None = None,
) -> pd.DataFrame:
    """Metrics per category over its whole test set (``defect_type == "all"``) and, with
    ``per_defect``, over each defect type together with the category's good frames.

    ``pro_connectivity`` (4 or 8) is how AUPRO splits a mask into defect regions.
    ``best_f1`` adds `BEST_F1_METRICS`. ``device`` is where to bin pixel scores, which
    is faster on a GPU and gives the same metrics. Histograms are built per category so
    each gets the full bin resolution over its own score range.
    """
    rows = []
    for category in dict.fromkeys(predictions.categories):
        in_category = np.flatnonzero(predictions.categories == category)
        histograms = build_pixel_histograms(
            predictions.masks[in_category],
            predictions.anomaly_maps[in_category],
            n_bins=n_bins,
            structure=region_structure(pro_connectivity),
            device=device,
        )
        defect_types = predictions.defect_types[in_category]
        labels = predictions.labels[in_category]
        image_scores = predictions.image_scores[in_category]

        groups = [("all", np.arange(len(in_category)))]
        if per_defect:
            for defect_type in sorted(set(defect_types) - {"good"}):
                selected = (defect_types == defect_type) | (defect_types == "good")
                groups.append((defect_type, np.flatnonzero(selected)))

        for defect_type, rows_in in groups:
            pixel = pixel_metrics(histograms, rows_in, fpr_limit=fpr_limit)
            row = {
                "category": category,
                "defect_type": defect_type,
                "n_images": len(rows_in),
                "n_anomalous": int(labels[rows_in].sum()),
                "image_auroc": image_auroc(labels[rows_in], image_scores[rows_in]),
                "image_aupr": image_aupr(labels[rows_in], image_scores[rows_in]),
                "pixel_auroc": pixel.auroc,
                "pixel_aupr": pixel.aupr,
                "aupro": pixel.aupro,
            }
            if best_f1:
                row["image_f1_max"] = image_f1_max(labels[rows_in], image_scores[rows_in])
                row["pixel_f1_max"] = pixel_f1_max(
                    histograms.positive[rows_in], histograms.negative[rows_in]
                )
            rows.append(row)
    return pd.DataFrame(rows)


class AnomalyModule(L.LightningModule):
    """A ``LightningModule`` whose ``forward(images)`` returns ``"anomaly_map"``
    ``(B, 1, h, w)`` and ``"pred_score"`` ``(B,)``; ``Trainer.test`` scores it into
    ``test_result``.

    Args:
        per_defect: Also score each defect type (with the good frames).
        n_bins: Histogram bins for the pixel metrics.
        fpr_limit: FPR limit for AUPRO.
        pro_connectivity: 4 (MVTec AD's official evaluation) or 8 (SubspaceAD, anomalib)
            connected defect regions for AUPRO.
        best_f1: Also report `BEST_F1_METRICS`, the image and pixel F1 at their best
            thresholds on the test set itself.
    """

    def __init__(
        self,
        per_defect: bool = True,
        n_bins: int = DEFAULT_N_BINS,
        fpr_limit: float = DEFAULT_FPR_LIMIT,
        pro_connectivity: int = 8,
        best_f1: bool = False,
    ) -> None:
        super().__init__()
        region_structure(pro_connectivity)  # fail at construction, not after testing
        self.per_defect = per_defect
        self.n_bins = n_bins
        self.fpr_limit = fpr_limit
        self.pro_connectivity = pro_connectivity
        self.best_f1 = best_f1
        self.test_result: EvalResult | None = None
        self._collector = PredictionCollector()

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        self._collector.add(batch, self(batch["image"]))

    def on_test_epoch_end(self) -> None:
        if self.trainer.world_size > 1:
            raise NotImplementedError("scoring runs on a single device; test with devices=1")
        predictions = self._collector.finish()
        metrics = score(
            predictions,
            per_defect=self.per_defect,
            n_bins=self.n_bins,
            fpr_limit=self.fpr_limit,
            pro_connectivity=self.pro_connectivity,
            best_f1=self.best_f1,
            device=self.device,
        )
        self.test_result = EvalResult(metrics=metrics, predictions=predictions)
