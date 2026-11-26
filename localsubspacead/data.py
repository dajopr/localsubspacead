"""Datasets in the MVTec AD layout (MVTec AD, and VisA and Real-IAD after
`localsubspacead.convert`), few-shot support sampling, the rotation augmentation of the
support set and a ``LightningDataModule`` serving them.

Every dataset has ``<category>/{train,test}/<defect_type>/<image>`` and, for each
anomalous test image, a mask at ``<category>/ground_truth/<defect_type>/<mask_name>``.
Items are dicts: ``image`` (float32 CHW), ``mask`` (float32 1HW, 0/1), ``label`` (0 good,
1 anomalous), ``category``, ``defect_type``, ``image_path``, ``mask_path`` and ``view``.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import lightning as L
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MVTEC_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

VISA_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)

REALIAD_CATEGORIES = (
    "audiojack",
    "bottle_cap",
    "button_battery",
    "end_cap",
    "eraser",
    "fire_hood",
    "mint",
    "mounts",
    "pcb",
    "phone_battery",
    "plastic_nut",
    "plastic_plug",
    "porcelain_doll",
    "regulator",
    "rolled_strip_base",
    "sim_card_set",
    "switch",
    "tape",
    "terminalblock",
    "toothbrush",
    "toy",
    "toy_brick",
    "transistor1",
    "u_block",
    "usb",
    "usb_adaptor",
    "vcpill",
    "wooden_beads",
    "woodstick",
    "zipper",
)


@dataclass(frozen=True)
class DatasetSpec:
    """How a dataset in the MVTec layout names its files.

    Args:
        name: Recorded in experiment configs.
        image_glob: Matches the images inside a defect-type directory.
        mask_name: Mask filename, formatted with the image's ``stem``.
        categories: Every category, in the dataset's canonical order.
    """

    name: str
    image_glob: str
    mask_name: str
    categories: tuple[str, ...]


MVTEC = DatasetSpec("mvtec", "*.png", "{stem}_mask.png", MVTEC_CATEGORIES)
# VisA's 1cls split, laid out by `localsubspacead.convert visa`
VISA = DatasetSpec("visa", "*.JPG", "{stem}.png", VISA_CATEGORIES)
# Real-IAD single-view, laid out by `localsubspacead.convert realiad`; 1024x1024 images
REALIAD = DatasetSpec("realiad", "*.jpg", "{stem}.png", REALIAD_CATEGORIES)

SPECS = {spec.name: spec for spec in (MVTEC, VISA, REALIAD)}


def default_transform(
    image_size: tuple[int, int] = (672, 672),
    interpolation: T.InterpolationMode = T.InterpolationMode.BICUBIC,
) -> T.Compose:
    """Square resize + ImageNet normalisation, applied to image and mask together:
    ``Resize`` uses nearest on a ``Mask`` whatever ``interpolation`` says, and
    ``ConvertImageDtype``/``Normalize`` leave its 0/1 values untouched."""
    return T.Compose(
        [
            T.Resize(tuple(image_size), interpolation=interpolation),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_records(root: Path, categories: list[str], split: str, spec: DatasetSpec) -> list[dict]:
    """Every frame of ``split``, sorted by (category, defect_type, filename)."""
    records = []
    for category in categories:
        directory = root / category / split
        mask_dir = root / category / "ground_truth"
        for defect_dir in sorted(directory.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect_type = defect_dir.name
            for image_path in sorted(defect_dir.glob(spec.image_glob)):
                mask_path = ""
                if defect_type != "good":
                    mask_path = str(
                        mask_dir / defect_type / spec.mask_name.format(stem=image_path.stem)
                    )
                records.append(
                    {
                        "image_path": str(image_path),
                        "mask_path": mask_path,
                        "label": int(defect_type != "good"),
                        "category": category,
                        "defect_type": defect_type,
                    }
                )
    return records


class MVTecDataset(Dataset):
    """The frames of one or more categories of a split (``"train"`` or ``"test"``).

    Args:
        root: Directory holding one subdirectory per category.
        category: One name or several.
        split: ``"train"`` or ``"test"``.
        transform: A torchvision v2 transform taking ``(image, mask)``.
        spec: The dataset's layout: `MVTEC`, `VISA` or `REALIAD`.
    """

    def __init__(
        self,
        root: str | Path,
        category: str | list[str],
        split: str,
        transform: Callable,
        spec: DatasetSpec,
    ) -> None:
        categories = [category] if isinstance(category, str) else list(category)
        self.transform = transform
        self.spec = spec
        self.records = find_records(Path(root), categories, split, spec)

    def __len__(self) -> int:
        return len(self.records)

    def load(self, idx: int) -> tuple[tv_tensors.Image, tv_tensors.Mask]:
        """Frame ``idx`` decoded at full resolution, untransformed: uint8 image, 0/1 mask."""
        record = self.records[idx]
        image = np.array(Image.open(record["image_path"]).convert("RGB"))
        if record["mask_path"]:
            mask = np.array(Image.open(record["mask_path"]).convert("L"))
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        return tv_tensors.Image(image.transpose(2, 0, 1)), tv_tensors.Mask(mask)

    def item(self, idx: int, image: tv_tensors.Image, mask: tv_tensors.Mask) -> dict:
        """The item for frame ``idx`` from a loaded (possibly augmented) image and mask."""
        # One call for the pair, so a random transform draws the same parameters for both
        image, mask = self.transform(image, mask)
        return {
            **self.records[idx],
            "image": image.as_subclass(torch.Tensor),
            "mask": mask.as_subclass(torch.Tensor).unsqueeze(0),
            "view": 0,
        }

    def __getitem__(self, idx: int) -> dict:
        return self.item(idx, *self.load(idx))


def few_shot_subset(dataset: MVTecDataset, shots: int | None, seed: int = 0) -> Subset:
    """``shots`` defect-free frames per category, drawn with ``seed``; None keeps them all.

    Each category draws from its own generator keyed on ``(seed, category)``, so a
    category's sample does not depend on which other categories the dataset holds. For a
    fixed seed the draws are nested: the 2-shot set contains the 1-shot set.
    """
    groups: dict[str, list[int]] = {}
    for idx, record in enumerate(dataset.records):
        if record["label"] == 0:
            groups.setdefault(record["category"], []).append(idx)

    indices = []
    for category, group in groups.items():
        if shots is None:
            indices += group
            continue
        if shots > len(group):
            raise ValueError(
                f"{shots}-shot needs {shots} good frames but {category} has {len(group)}"
            )
        rng = np.random.default_rng([seed, zlib.crc32(category.encode())])
        indices += rng.permutation(group)[:shots].tolist()

    return Subset(dataset, sorted(indices))


def _as_list(batch: list) -> list:
    return batch


class CachedDataset(Dataset):
    """Every item of an `MVTecDataset` decoded once and held in memory, so one category's
    test split serves all its runs. Read it with ``num_workers=0``: workers would copy
    the cache."""

    def __init__(self, dataset: MVTecDataset, num_workers: int = 0, batch_size: int = 32):
        self.records = dataset.records
        loader = DataLoader(
            dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=_as_list
        )
        self.items = [item for batch in loader for item in batch]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def default_rotation() -> T.RandomRotation:
    """The support augmentation: a rotation in [0, 345] degrees, nearest interpolation,
    black corners, no expansion."""
    return T.RandomRotation(
        degrees=(0, 345), interpolation=T.InterpolationMode.NEAREST, expand=False, fill=0
    )


@dataclass(frozen=True)
class AugmentSpec:
    """Settings for `AugmentedSupport`; ``augment=None`` means `default_rotation`."""

    n_views: int = 30
    augment: Callable | None = None
    exclude_categories: tuple[str, ...] = ("transistor",)


class AugmentedSupport(Dataset):
    """Each frame of a support set as its original (view 0) plus ``n_views`` augmented
    views (1..n_views), each item tagged with its ``view``.

    ``augment`` runs on the full-resolution uint8 image and mask, before the dataset's
    transform resizes them. View ``v`` of an image draws from the torch RNG seeded with
    ``(seed, image, v)``, where the image is identified by its category, defect type and
    filename, so views are reproducible and the same image gets the same views at every
    shot count. The global RNG is left untouched. Frames of ``exclude_categories`` yield
    view 0 only (MVTec AD's transistor has "misplaced" defects a rotation would mimic).
    """

    def __init__(
        self,
        dataset: Subset,
        n_views: int = 30,
        augment: Callable | None = None,
        seed: int = 0,
        exclude_categories: tuple[str, ...] | list[str] = ("transistor",),
    ) -> None:
        self.base, base_indices = dataset.dataset, list(dataset.indices)
        self.n_views = n_views
        self.augment = augment or default_rotation()
        self.seed = seed
        self.exclude_categories = tuple(exclude_categories)
        self.index = [
            (idx, view)
            for idx in base_indices
            for view in range(
                1
                if self.base.records[idx]["category"] in self.exclude_categories
                else n_views + 1
            )
        ]
        self.records = [self.base.records[idx] for idx, _ in self.index]

    def __len__(self) -> int:
        return len(self.index)

    def _view_seed(self, idx: int, view: int) -> int:
        record = self.base.records[idx]
        name = f"{record['category']}/{record['defect_type']}/{Path(record['image_path']).name}"
        key = zlib.crc32(name.encode())
        return int(np.random.SeedSequence([self.seed, key, view]).generate_state(1)[0])

    def __getitem__(self, i: int) -> dict:
        idx, view = self.index[i]
        image, mask = self.base.load(idx)
        if view > 0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self._view_seed(idx, view))
                image, mask = self.augment(image, mask)
        return {**self.base.item(idx, image, mask), "view": view}


class FewShotDataModule(L.LightningDataModule):
    """One category, few-shot.

    ``train_dataloader`` serves ``shots`` defect-free train frames (all when None), each
    expanded into augmented views with ``support_aug``; ``test_dataloader`` the test split.

    Args:
        root: Dataset directory, one subdirectory per category.
        category: The category.
        shots: Defect-free training frames; None keeps them all.
        seed: Picks the shots and the augmented views; see `few_shot_subset`.
        transform: A torchvision v2 transform over ``(image, mask)``, for every split.
        spec: The dataset's layout.
        support_aug: Augmented views of each training frame; None: no augmentation.
        test_dataset: A prebuilt test split (e.g. a `CachedDataset`) to use instead of
            reading one.
        batch_size, num_workers: DataLoader settings. A `CachedDataset` is read with
            ``num_workers=0``.
    """

    def __init__(
        self,
        root: str | Path,
        category: str,
        shots: int | None,
        seed: int,
        transform: Callable,
        spec: DatasetSpec,
        support_aug: AugmentSpec | None = None,
        test_dataset: Dataset | None = None,
        batch_size: int = 4,
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.category = category
        self.shots = shots
        self.seed = seed
        self.transform = transform
        self.spec = spec
        self.support_aug = support_aug
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train: Dataset | None = None
        self.test: Dataset | None = test_dataset

    def setup(self, stage: str | None = None) -> None:
        if self.train is not None:
            return
        train = MVTecDataset(self.root, self.category, "train", self.transform, self.spec)
        self.train = few_shot_subset(train, self.shots, self.seed)
        if self.support_aug is not None:
            aug = self.support_aug
            self.train = AugmentedSupport(
                self.train,
                n_views=aug.n_views,
                augment=aug.augment,
                seed=self.seed,
                exclude_categories=aug.exclude_categories,
            )
        if self.test is None:
            self.test = MVTecDataset(self.root, self.category, "test", self.transform, self.spec)

    def _loader(self, dataset: Dataset, shuffle: bool = False) -> DataLoader:
        # Worker start-up dominates for a handful of shots
        cached = isinstance(dataset, CachedDataset)
        workers = 0 if cached or len(dataset) <= self.batch_size else self.num_workers
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=workers
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train, shuffle=True)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test)
