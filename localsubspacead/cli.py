"""``localsubspacead``: run few-shot experiments, summarize them, convert datasets.

    localsubspacead run --dataset mvtec --root data/mvtec --model dinov2 --devices 0 1 2 3
    localsubspacead summarize runs/mvtec/local_subspace_dinov2
    localsubspacead convert visa data/visa_raw data/visa
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    import pandas as pd

    from localsubspacead.data import SPECS
    from localsubspacead.evaluation import BEST_F1_METRICS, METRICS
except ImportError as e:
    raise SystemExit(
        f"localsubspacead: the CLI needs the experiments extra ({e}); "
        "install localsubspacead[experiments]"
    ) from e

ROOT_VARIABLES = {"mvtec": "MVTEC_ROOT", "visa": "VISA_ROOT", "realiad": "REALIAD_ROOT"}


def _shots(value: str) -> int | None:
    return None if value == "full" else int(value)


def _run(args: argparse.Namespace) -> None:
    from localsubspacead.experiment import ExperimentConfig, FewShotExperiment, table

    root = args.root or os.environ.get(ROOT_VARIABLES[args.dataset])
    if root is None:
        raise SystemExit(f"pass --root or set ${ROOT_VARIABLES[args.dataset]}")
    config = ExperimentConfig(
        dataset=args.dataset,
        root=root,
        model=args.model,
        categories=args.categories,
        shots=args.shots,
        seeds=args.seeds,
        num_clusters=args.num_clusters,
        tau=args.tau,
        image_size=args.image_size,
        n_views=args.n_views,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    output_dir = None if args.output_dir == "none" else Path(args.output_dir) / config.name
    experiment = FewShotExperiment(config, output_dir, force=args.force)
    results = experiment.run(devices=args.devices, progress=not args.no_progress)
    if output_dir is not None:
        print(f"results in {output_dir}")
    for metric in ("image_auroc", "pixel_auroc", "aupro"):
        print(f"\n{metric} (%)\n{table(results, metric).to_string()}")


def _summarize(args: argparse.Namespace) -> None:
    from localsubspacead.experiment import read_results, table

    results = read_results(args.output_dir)
    for metric in args.metrics:
        print(f"\n{metric} (%)\n{table(results, metric, args.decimals).to_string()}")


def _convert(args: argparse.Namespace) -> None:
    from localsubspacead.convert import convert_realiad, convert_visa

    convert = convert_visa if args.dataset == "visa" else convert_realiad
    n = convert(args.src, args.dst, args.split, args.categories, args.symlink)
    print(f"wrote {n} images to {args.dst}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="localsubspacead", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(required=True)

    run = commands.add_parser("run", help="fit and test every (category, shots, seed)")
    run.add_argument("--dataset", required=True, choices=sorted(SPECS))
    run.add_argument("--root", help="dataset directory; default $MVTEC_ROOT, $VISA_ROOT or $REALIAD_ROOT")
    run.add_argument("--model", default="dinov2", choices=["dinov2", "dinov3"])
    run.add_argument("--categories", nargs="+", help="default: all of the dataset")
    run.add_argument("--shots", nargs="+", type=_shots, default=[1, 2, 4], help="'full' for every training image")
    run.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    run.add_argument("--num-clusters", type=int, default=128, help="K")
    run.add_argument("--tau", type=float, default=0.99, help="explained variance per subspace")
    run.add_argument("--image-size", type=int, default=672)
    run.add_argument("--n-views", type=int, default=30, help="rotations per support image")
    run.add_argument("--batch-size", type=int, default=4)
    run.add_argument("--num-workers", type=int, default=4)
    run.add_argument("--devices", nargs="*", type=int, default=[], help="GPU indices, one worker each")
    run.add_argument("--output-dir", default="runs", help="'none' keeps results in memory")
    run.add_argument("--force", action="store_true", help="resume a directory made with other settings")
    run.add_argument("--no-progress", action="store_true")
    run.set_defaults(func=_run)

    summarize = commands.add_parser("summarize", help="tables of mean ± std over seeds")
    summarize.add_argument("output_dir", type=Path)
    summarize.add_argument("--metrics", nargs="+", default=[*METRICS, *BEST_F1_METRICS])
    summarize.add_argument("--decimals", type=int, default=1)
    summarize.set_defaults(func=_summarize)

    convert = commands.add_parser("convert", help="lay out VisA or Real-IAD like MVTec AD")
    convert.add_argument("dataset", choices=["visa", "realiad"])
    convert.add_argument("src", type=Path, help="the raw download")
    convert.add_argument("dst", type=Path, help="output root")
    convert.add_argument("--split", type=Path, help="VisA: split CSV (default <src>/split_csv/1cls.csv); Real-IAD: JSON directory (default <src>/realiad_jsons_sv)")
    convert.add_argument("--categories", nargs="+", help="default: all")
    convert.add_argument("--symlink", action="store_true", help="symlink images, don't copy")
    convert.set_defaults(func=_convert)

    args = parser.parse_args(argv)
    pd.set_option("display.width", 200)
    args.func(args)


if __name__ == "__main__":
    main()
