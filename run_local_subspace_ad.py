"""Run LocalSubspaceAD (DINOv2) on one MVTec AD category with one shot; nothing is written.

MVTEC_ROOT=/path/to/mvtec uv run run_local_subspace_ad.py
"""

import os

from localsubspacead import ExperimentConfig, FewShotExperiment


def main() -> None:
    config = ExperimentConfig(
        dataset="mvtec",
        root=os.environ["MVTEC_ROOT"],
        model="dinov2",
        categories=["bottle"],
        shots=[1],
        seeds=[42],
    )
    results = FewShotExperiment(config).run()  # no output_dir: results stay in memory
    print(results[["category", "defect_type", "image_auroc", "pixel_auroc", "aupro"]])


# DataLoader workers re-import this file (Python 3.14 starts them via forkserver)
if __name__ == "__main__":
    main()
