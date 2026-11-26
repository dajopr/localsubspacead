"""Convert raw VisA and Real-IAD downloads into the MVTec layout `localsubspacead.data` reads.

VisA ships its images under ``<category>/Data/{Images,Masks}/{Normal,Anomaly}/`` and its
splits as CSVs; the 1cls split (``split_csv/1cls.csv``) becomes what VisA's own
``prepare_data.py`` produces:

    <dst>/<category>/train/good/<name>.JPG
    <dst>/<category>/test/{good,bad}/<name>.JPG
    <dst>/<category>/ground_truth/bad/<stem>.png     (0/255 mask)

Real-IAD ships its images and masks under ``<category>/{OK,NG/<defect_type>}/<sample>/``
and its splits as one JSON per category; the single-view split (``realiad_jsons_sv/``)
becomes, with the per-sample directories flattened away,

    <dst>/<category>/train/good/<name>.jpg
    <dst>/<category>/test/{good,<defect_type>}/<name>.jpg
    <dst>/<category>/ground_truth/<defect_type>/<stem>.png     (0/255 mask)

Images are copied byte for byte (or symlinked with ``--symlink``); masks are rewritten as
0/255, any nonzero pixel counting as anomalous.

    localsubspacead convert visa <raw VisA root> <dst>
    localsubspacead convert realiad <raw Real-IAD root> <dst>
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm


def _write(rows: list[tuple], dst: Path, desc: str, symlink: bool) -> int:
    """Write ``(category, split, defect_type, image, mask)`` rows under ``dst``."""
    for category in sorted({row[0] for row in rows}):
        if (dst / category).exists():
            raise FileExistsError(f"{dst / category} already exists")
    targets: set[Path] = set()
    for category, split, defect_type, image, mask in tqdm(rows, desc=desc):
        target = dst / category / split / defect_type / image.name
        if target in targets:
            raise ValueError(f"two images map to {target}")
        targets.add(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if symlink:
            os.symlink(image.resolve(), target)
        else:
            shutil.copyfile(image, target)
        if defect_type != "good":
            if mask is None:
                raise ValueError(f"{image} is anomalous but has no mask")
            pixels = np.array(Image.open(mask).convert("L"))
            mask_target = dst / category / "ground_truth" / defect_type / f"{image.stem}.png"
            mask_target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(((pixels > 0) * 255).astype(np.uint8)).save(mask_target)
    return len(targets)


def convert_visa(
    src: str | Path,
    dst: str | Path,
    split_csv: str | Path | None = None,
    categories: list[str] | None = None,
    symlink: bool = False,
) -> int:
    """Write the split in ``split_csv`` (default ``<src>/split_csv/1cls.csv``, columns
    ``object,split,label,image,mask``) under ``dst``; returns the number of images."""
    src, dst = Path(src), Path(dst)
    split_csv = Path(split_csv) if split_csv is not None else src / "split_csv" / "1cls.csv"
    with open(split_csv, newline="") as f:
        records = [r for r in csv.DictReader(f) if not categories or r["object"] in categories]
    if categories and (missing := set(categories) - {r["object"] for r in records}):
        raise ValueError(f"not in {split_csv}: {sorted(missing)}")
    rows = []
    for r in records:
        anomalous = r["label"] != "normal"
        rows.append(
            (
                r["object"],
                r["split"],
                "bad" if anomalous else "good",
                src / r["image"],
                src / r["mask"] if anomalous else None,
            )
        )
    return _write(rows, dst, "VisA", symlink)


def convert_realiad(
    src: str | Path,
    dst: str | Path,
    json_dir: str | Path | None = None,
    categories: list[str] | None = None,
    symlink: bool = False,
) -> int:
    """Write the split in ``json_dir`` (default ``<src>/realiad_jsons_sv``: one
    ``<category>.json`` each, with ``meta.prefix``, ``meta.normal_class`` and
    ``train``/``test`` lists of ``{anomaly_class, image_path, mask_path}``) under ``dst``;
    returns the number of images."""
    src, dst = Path(src), Path(dst)
    json_dir = Path(json_dir) if json_dir is not None else src / "realiad_jsons_sv"
    available = sorted(path.stem for path in json_dir.glob("*.json"))
    if categories and (missing := set(categories) - set(available)):
        raise ValueError(f"not in {json_dir}: {sorted(missing)}")
    rows = []
    for category in sorted(categories) if categories else available:
        with open(json_dir / f"{category}.json") as f:
            split = json.load(f)
        prefix = src / split["meta"]["prefix"]
        normal_class = split["meta"]["normal_class"]
        for split_name in ("train", "test"):
            for r in split[split_name]:
                defect_type = "good" if r["anomaly_class"] == normal_class else r["anomaly_class"]
                mask = prefix / r["mask_path"] if r["mask_path"] else None
                rows.append((category, split_name, defect_type, prefix / r["image_path"], mask))
    return _write(rows, dst, "Real-IAD", symlink)
