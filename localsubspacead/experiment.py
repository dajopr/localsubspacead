"""Few-shot experiments: every (category, shots, seed) fits a fresh `LocalSubspaceAD` on
``shots`` support images (plus their rotations) and tests it on the category's test split.

    config = ExperimentConfig(dataset="mvtec", root="data/mvtec", model="dinov2")
    experiment = FewShotExperiment(config, output_dir="runs/mvtec/local_subspace_dinov2")
    results = experiment.run(devices=[0, 1])  # one row per (category, shots, seed, defect_type)
    table(results, "image_auroc")             # categories x shots, "mean ± std" in %

With an ``output_dir`` every finished run is appended to ``results.jsonl`` straight away
(and its per-image scores written to ``scores/<run>.csv``), and a rerun skips the runs
already there, so an interrupted experiment resumes and a wider grid only runs what is new.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import queue
import traceback
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.utilities.seed import isolate_rng
from tqdm.auto import tqdm

from localsubspacead.data import (
    SPECS,
    AugmentSpec,
    CachedDataset,
    FewShotDataModule,
    MVTecDataset,
    default_transform,
)
from localsubspacead.evaluation import BEST_F1_METRICS, METRICS
from localsubspacead.extractor import HFViTExtractor
from localsubspacead.model import LocalSubspaceAD

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Backbone:
    model_tag: str
    hidden_states: tuple[int, ...]
    combine: str = "mean"
    cluster_state: int | None = None  # the hidden state k-means runs in, with "concat"


BACKBONES = {
    # DINOv2-G with registers, the mean of hidden states 23..29
    "dinov2": Backbone("facebook/dinov2-with-registers-giant", tuple(range(23, 30))),
    # DINOv3 ViT-L/16, hidden states 16, 20 and 24 concatenated, clustered in state 20
    "dinov3": Backbone(
        "facebook/dinov3-vitl16-pretrain-lvd1689m", (16, 20, 24), "concat", cluster_state=20
    ),
}


@dataclass
class ExperimentConfig:
    """One dataset x one backbone, over a grid of categories x shots x seeds.

    Args:
        dataset: ``"mvtec"``, ``"visa"`` or ``"realiad"``.
        root: Dataset directory in the MVTec layout, one subdirectory per category.
        model: A key of `BACKBONES`.
        categories: None: every category of the dataset.
        shots: Support images per run; None in the list means every training image.
        seeds: One run per seed; the seed picks the shots and their rotations.
        num_clusters, tau: `LocalSubspaceAD`'s K and explained variance.
        image_size: Images and masks are resized to ``image_size`` squared, so pixel
            metrics are computed at that resolution. A multiple of the patch size.
        n_views: Rotated views of every support image, on top of the original.
        batch_size, num_workers: DataLoader settings.
    """

    dataset: str
    root: str
    model: str = "dinov2"
    categories: list[str] | None = None
    shots: list[int | None] = field(default_factory=lambda: [1, 2, 4])
    seeds: list[int] = field(default_factory=lambda: list(range(42, 52)))
    num_clusters: int = 128
    tau: float = 0.99
    image_size: int = 672
    n_views: int = 30
    batch_size: int = 4
    num_workers: int = 4

    def __post_init__(self) -> None:
        if self.dataset not in SPECS:
            raise ValueError(f"dataset must be one of {sorted(SPECS)}, got {self.dataset!r}")
        if self.model not in BACKBONES:
            raise ValueError(f"model must be one of {sorted(BACKBONES)}, got {self.model!r}")
        if self.categories is None:
            self.categories = list(SPECS[self.dataset].categories)

    @property
    def name(self) -> str:
        """The default output directory, relative to the output root."""
        return f"{self.dataset}/local_subspace_{self.model}"

    def settings(self) -> dict[str, Any]:
        """What changes results; an output directory holds the runs of one setting. The
        grid may grow, and the root and loader settings may change between sessions."""
        unhashed = ("root", "categories", "shots", "seeds", "batch_size", "num_workers")
        return {k: v for k, v in asdict(self).items() if k not in unhashed}


@dataclass(frozen=True)
class Run:
    category: str
    shots: int | None  # None: every training image
    seed: int

    @property
    def key(self) -> tuple[str, int | None, int]:
        return (self.category, self.shots, self.seed)

    @property
    def name(self) -> str:
        return f"{self.category}_{'full' if self.shots is None else self.shots}shot_seed{self.seed}"


# Warnings expected for an optimizer-free one-epoch fit, which would repeat every run
_QUIET = (
    r".*configure_optimizers.*returned.*None.*",
    r".*`training_step` returned `None`.*",
    r".*does not have many workers.*",
    r".*smaller than the logging interval.*",
    r".*Consider setting `persistent_workers=True`.*",
    r".*module\(s\) in eval mode at the start of training.*",  # the frozen backbone
    r".*isinstance\(treespec, LeafSpec\)` is deprecated.*",
)
_QUIET_LOGGERS = ("lightning.pytorch.utilities.rank_zero", "lightning.pytorch.accelerators.cuda")


@contextmanager
def _quiet_lightning():
    loggers = [logging.getLogger(name) for name in _QUIET_LOGGERS]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.WARNING)
    with warnings.catch_warnings():
        for message in _QUIET:
            warnings.filterwarnings("ignore", message=message)
        try:
            yield
        finally:
            for logger, level in zip(loggers, levels):
                logger.setLevel(level)


class FewShotExperiment:
    """Every run of an `ExperimentConfig`, recorded in ``output_dir`` (None keeps the
    results in memory only). The backbone loads once per process; each category's test
    split is decoded once for all its runs."""

    def __init__(
        self,
        config: ExperimentConfig,
        output_dir: str | Path | None = None,
        force: bool = False,
    ) -> None:
        self.config = config
        self.spec = SPECS[config.dataset]
        self.backbone = BACKBONES[config.model]
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.force = force
        self.transform = default_transform((config.image_size, config.image_size))
        self.support_aug = AugmentSpec(n_views=config.n_views) if config.n_views else None
        self._extractor: HFViTExtractor | None = None
        self._device: int | None = None  # the GPU this process runs on; None: the first
        self._rows: list[dict[str, Any]] = []

    @property
    def runs(self) -> list[Run]:
        c = self.config
        return [Run(cat, shots, seed) for cat in c.categories for shots in c.shots for seed in c.seeds]

    @property
    def results_path(self) -> Path | None:
        return self.output_dir / "results.jsonl" if self.output_dir else None

    # --- the model ---------------------------------------------------------------------

    @property
    def extractor(self) -> HFViTExtractor:
        if self._extractor is None:
            # Building may draw random numbers; isolated so every run sees the RNG state
            # its seed sets, whatever process or position it runs in
            with isolate_rng():
                b = self.backbone
                self._extractor = HFViTExtractor(b.model_tag, list(b.hidden_states), b.combine)
        return self._extractor

    def module(self, run: Run) -> LocalSubspaceAD:
        return LocalSubspaceAD(
            self.extractor,
            num_clusters=self.config.num_clusters,
            tau=self.config.tau,
            cluster_state=self.backbone.cluster_state,
            best_f1=True,
        )

    # --- running -----------------------------------------------------------------------

    def prepare(self) -> None:
        """Write ``config.json``; refuse an output directory with other settings."""
        if self.output_dir is None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.output_dir / "config.json"
        settings = self.config.settings()
        if config_path.exists() and self.results_path.exists():
            previous = json.loads(config_path.read_text()).get("settings")
            if previous != settings:
                message = f"{self.output_dir} holds runs of other settings: {previous}"
                if not self.force:
                    raise RuntimeError(f"{message}; use another output directory, or --force")
                log.warning("%s; adding to it anyway (--force)", message)
        config_path.write_text(
            json.dumps({"settings": settings, "config": asdict(self.config)}, indent=2)
        )

    def todo(self) -> list[Run]:
        """The runs not already recorded."""
        done = {(row["category"], row["shots"], row["seed"]) for row in self._load_rows()}
        return [run for run in self.runs if run.key not in done]

    def run(self, devices: Sequence[int] = (), progress: bool = True) -> pd.DataFrame:
        """Run everything not already recorded and return all results. With several
        ``devices`` (indices into the visible GPUs), one worker process runs on each."""
        self.prepare()
        todo = self.todo()
        if len(devices) > 1:
            self._run_parallel(todo, list(devices), progress)
            return self.results()
        if len(devices) == 1:
            self._device = devices[0]
        with tqdm(total=len(todo), desc="Runs", disable=not progress) as bar:
            for category in self.config.categories:
                runs = [run for run in todo if run.category == category]
                if not runs:
                    continue
                bar.set_postfix_str(category)
                for outcome in self.run_category(category, runs):
                    self.record(outcome)
                    bar.update()
        return self.results()

    def run_category(self, category: str, runs: Sequence[Run]) -> Iterator[dict[str, Any]]:
        """Fit and test ``runs``, all of ``category``, yielding each outcome for `record`."""
        test = CachedDataset(
            MVTecDataset(self.config.root, category, "test", self.transform, self.spec),
            num_workers=self.config.num_workers,
            batch_size=self.config.batch_size,
        )
        for run in runs:
            yield self.run_one(run, test)

    def run_one(self, run: Run, test_dataset=None) -> dict[str, Any]:
        """Fit and test one run; returns its metric rows and per-image scores."""
        with _quiet_lightning():
            L.seed_everything(run.seed, verbose=False)
            datamodule = FewShotDataModule(
                self.config.root,
                run.category,
                shots=run.shots,
                seed=run.seed,
                transform=self.transform,
                spec=self.spec,
                support_aug=self.support_aug,
                test_dataset=test_dataset,
                batch_size=self.config.batch_size,
                num_workers=self.config.num_workers,
            )
            module = self.module(run)
            trainer = L.Trainer(
                accelerator="auto",
                devices=1 if self._device is None else [self._device],
                max_epochs=1,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
            )
            start = perf_counter()
            trainer.fit(module, datamodule=datamodule)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            trainer.test(module, datamodule=datamodule, verbose=False)
            test_seconds = perf_counter() - start

        result = module.test_result
        pro_connectivity, fpr_limit = module.pro_connectivity, module.fpr_limit
        del module, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rows = [
            {
                **asdict(run),
                "n_train": len(datamodule.train),
                **row,
                "pro_connectivity": pro_connectivity,
                "fpr_limit": fpr_limit,
                "fit_seconds": fit_seconds,
                "test_seconds": test_seconds,
            }
            for row in result.metrics.to_dict("records")
        ]
        return {"run": run, "rows": rows, "scores": result.predictions.scores_frame()}

    def record(self, outcome: dict[str, Any]) -> None:
        """Append an outcome of `run_one` to ``results.jsonl`` and ``scores/``."""
        rows = [_jsonable(row) for row in outcome["rows"]]
        if self.output_dir is None:
            self._rows += rows
            return
        scores_dir = self.output_dir / "scores"
        scores_dir.mkdir(exist_ok=True)
        # Before results.jsonl, so a run counted as done always has its scores
        outcome["scores"].to_csv(scores_dir / f"{outcome['run'].name}.csv", index=False)
        with self.results_path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def _load_rows(self) -> list[dict[str, Any]]:
        if self.results_path is None or not self.results_path.exists():
            return list(self._rows)
        with self.results_path.open() as f:
            return [json.loads(line) for line in f if line.strip()]

    def results(self) -> pd.DataFrame:
        """Every recorded row, including those from earlier sessions in ``output_dir``."""
        return results_frame(self._load_rows())

    # --- several GPUs ------------------------------------------------------------------

    def _run_parallel(self, todo: list[Run], devices: list[int], progress: bool) -> None:
        """Workers take whole categories off a queue (or (category, shots) when there are
        fewer categories than workers), so a category's test split is decoded once; this
        process alone records their outcomes."""
        units = [[run for run in todo if run.category == c] for c in self.config.categories]
        units = [unit for unit in units if unit]
        if len(units) < len(devices):
            units = [
                [run for run in unit if run.shots == shots]
                for unit in units
                for shots in dict.fromkeys(run.shots for run in unit)
            ]
        if not units:
            return

        context = mp.get_context("spawn")
        work, results = context.Queue(), context.Queue()
        for unit in units:
            work.put(unit)
        for _ in devices:
            work.put(None)
        workers = [
            context.Process(
                target=_worker,
                args=(asdict(self.config), device, work, results),
                name=f"worker{i}-gpu{device}",
            )
            for i, device in enumerate(devices)
        ]
        failures, remaining = [], len(units)
        bar = tqdm(total=len(todo), desc="Runs", disable=not progress)
        try:
            for worker in workers:
                worker.start()
            while remaining:
                try:
                    kind, payload = results.get(timeout=10)
                except queue.Empty:
                    if not any(worker.is_alive() for worker in workers):
                        break
                    continue
                if kind == "outcome":
                    self.record(payload)
                    bar.update()
                    bar.set_postfix_str(payload["run"].name)
                else:
                    remaining -= 1
                    if kind == "failed":
                        failures.append(payload)
                        log.error("category %s failed:\n%s", *payload)
            for worker in workers:
                worker.join()
        finally:
            bar.close()
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        if failures or remaining:
            failed = ", ".join(category for category, _ in failures)
            raise RuntimeError(
                f"{len(failures)} work units failed ({failed}) and {remaining} were lost to "
                "dead workers; rerun to resume the missing runs"
            )


def _worker(config: dict[str, Any], device: int, work, results) -> None:
    # Only this GPU, set before anything touches CUDA; `device` indexes the visible ones
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device] if visible else str(device)
    experiment = FewShotExperiment(ExperimentConfig(**config))
    while (runs := work.get()) is not None:
        category = runs[0].category
        try:
            for outcome in experiment.run_category(category, runs):
                results.put(("outcome", outcome))
        except Exception:
            results.put(("failed", (category, traceback.format_exc())))
        else:
            results.put(("done", category))


# --- results -----------------------------------------------------------------------------


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    """Plain python scalars, with NaN metrics as null so the file stays valid JSON."""
    out = {}
    for key, value in row.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and np.isnan(value):
            value = None
        out[key] = value
    return out


def results_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["shots"] = frame["shots"].astype("Int64")  # <NA> is full-shot
    for metric in (*METRICS, *BEST_F1_METRICS):
        if metric in frame:
            frame[metric] = frame[metric].astype(float)
    return frame


def read_results(output_dir: str | Path) -> pd.DataFrame:
    """The rows of an output directory's ``results.jsonl``."""
    with (Path(output_dir) / "results.jsonl").open() as f:
        return results_frame([json.loads(line) for line in f if line.strip()])


def _shot_labels(shots: pd.Series) -> pd.Categorical:
    """Shot counts as ordered labels, full-shot ("full") last."""
    counts = sorted(int(s) for s in shots.dropna().unique())
    labels = shots.astype("string").fillna("full")
    order = [str(c) for c in counts] + (["full"] if shots.isna().any() else [])
    return pd.Categorical(labels, categories=order, ordered=True)


def summarize(results: pd.DataFrame, metrics: Sequence[str] | None = None) -> pd.DataFrame:
    """Mean and std over seeds per (shots, category), on each category's whole test set.

    The ``"mean"`` category averages over categories within each seed first and then
    takes mean and std over seeds, so its std is the seed variance of the benchmark mean
    rather than the spread between categories.
    """
    if metrics is None:
        metrics = [m for m in (*METRICS, *BEST_F1_METRICS) if m in results]
    metrics = list(metrics)
    overall = results[results["defect_type"] == "all"].copy()
    overall["shots"] = _shot_labels(overall["shots"])
    categories = list(dict.fromkeys(overall["category"]))
    per_seed_mean = (
        overall.groupby(["shots", "seed"], observed=True)[metrics]
        .mean()
        .reset_index()
        .assign(category="mean")
    )
    combined = pd.concat(
        [overall[["category", "shots", "seed", *metrics]], per_seed_mean], ignore_index=True
    )
    combined["category"] = pd.Categorical(
        combined["category"], categories=[*categories, "mean"], ordered=True
    )
    return combined.groupby(["shots", "category"], observed=True)[metrics].agg(["mean", "std"])


def table(results: pd.DataFrame, metric: str = "image_auroc", decimals: int = 1) -> pd.DataFrame:
    """Categories x shots of ``"mean ± std"`` over seeds for one metric, in %."""
    stats = summarize(results, [metric])[metric] * 100
    fmt = f".{decimals}f"
    text = stats["mean"].map(lambda m: f"{m:{fmt}}") + stats["std"].map(
        lambda s: "" if pd.isna(s) else f" ± {s:{fmt}}"
    )
    return text.unstack("shots")
