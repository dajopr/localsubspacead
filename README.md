# LocalSubspaceAD

Few-shot anomaly detection with a mixture of local PCA subspaces over frozen DINOv2 /
DINOv3 patch features. The support patches (each shot plus 30 rotations of it) are
clustered with k-means on their features. Each cluster gets its own PCA
subspace, keeping 99% of its variance. A test patch is scored by its smallest squared
reconstruction residual over the K = 128 subspaces. The anomaly map is these scores
upsampled and blurred, and the image score is the mean of the top 1% of the map.

## Installation

Needs Python 3.14. The experiments need an NVIDIA GPU with CUDA 13 (k-means runs on the
GPU through cuML). DINOv2-G at 672 px with batch size 4 fits a 24 GB card.

```bash
uv sync                                       # everything, for the experiments
pip install -e ".[experiments,cuml]"          # the same with pip
pip install -e .                              # the core only: torch and numpy
```

The core is `LocalSubspaceDetector`, the model as a plain torch module, with `LocalPCA`,
`kmeans_partition` and the scoring helpers. It takes any extractor that maps
`(B, 3, H, W)` images to `(B, h*w, C)` patch tokens and has `patch_size`, `num_states`
and `hidden_states`:

```python
from localsubspacead import LocalSubspaceDetector

detector = LocalSubspaceDetector(extractor).fit(support_images)  # or an iterable of batches
out = detector(test_images)  # {"pred_score": (B,), "anomaly_map": (B, 1, H, W)}
```

Its k-means runs in torch by default; `kmeans_backend="cuml"` (the `cuml` extra) is the
one the experiments and the published results use. The two give different partitions.

## Data

The code reads datasets in the MVTec AD layout:
`<category>/{train,test}/<defect_type>/<image>`, with masks in
`<category>/ground_truth/<defect_type>/`.

- **MVTec AD**: use the official download as it is.
- **VisA**: convert the raw download to its 1cls split:
  `localsubspacead convert visa <visa_raw> <visa>`
- **Real-IAD**: convert the single-view (C1) split. The images are 1024 px; the masks
  must be in the download.
  `localsubspacead convert realiad <realiad_raw> <realiad>`

Both conversions take `--symlink` to link images instead of copying them.

## Running the experiments

Every (category, shots, seed) run fits a fresh model and tests it on the category's full
test split. The defaults are the paper's setting: 1, 2 and 4 shots, and seeds 42 to 51.

```bash
localsubspacead run --dataset mvtec   --root <mvtec>   --model dinov2 --devices 0 1 2 3
localsubspacead run --dataset visa    --root <visa>    --model dinov2 --devices 0 1 2 3
localsubspacead run --dataset realiad --root <realiad> --model dinov2 --devices 0 1 2 3
localsubspacead run --dataset mvtec   --root <mvtec>   --model dinov3      # one GPU
```

- `--model dinov2`: DINOv2-G with registers, the mean of hidden states 23 to 29.
- `--model dinov3`: DINOv3 ViT-L/16, hidden states 16, 20 and 24, each with its own
  subspaces on one shared partition (clustered in state 20). Patch scores sum over the
  states.
- `--devices`: one worker process per GPU. Each worker takes whole categories off a queue.
- `--categories`, `--shots` (`full` for every training image), `--seeds`,
  `--num-clusters`, `--tau`, `--n-views` and `--image-size` change the grid or the method.
- `--root` can also come from `$MVTEC_ROOT`, `$VISA_ROOT` or `$REALIAD_ROOT`.

Results go to `runs/<dataset>/local_subspace_<model>/`:

- `results.jsonl` has one row per run and defect type. The `all` row is the whole test
  split; a defect-type row covers that type plus the good images.
- `scores/<run>.csv` has the per-image scores.

Each finished run is written straight away. Rerunning the same command skips the runs
already there, so an interrupted experiment resumes and a wider grid runs only what is new.
To print tables of mean ± std over seeds (the `mean` row averages categories within each
seed first):

```bash
localsubspacead summarize runs/mvtec/local_subspace_dinov2
```

A single run from Python (`MVTEC_ROOT=<mvtec> uv run run_local_subspace_ad.py`):

```python
from localsubspacead import ExperimentConfig, FewShotExperiment

config = ExperimentConfig(dataset="mvtec", root="<mvtec>", categories=["bottle"], shots=[1], seeds=[42])
results = FewShotExperiment(config).run()
```

## Evaluation

All metrics are computed at 672 × 672, on images and masks resized together (masks
with nearest-neighbour):

- image AUROC and AUPR;
- pixel AUROC and AUPR;
- AUPRO up to an FPR of 0.3, with 8-connected defect regions;
- image and pixel F1 at their best threshold on the test set (`image_f1_max`,
  `pixel_f1_max`).

The pixel metrics come from per-image histograms of 16,384 quantile bins. They are
within 1e-7 (AUROC) and 1e-4 (AUPR) of the exact values.

Setting `LOCALSUBSPACEAD_FEATURE_CACHE=<dir>` caches the backbone features on disk, one
file per image, which speeds up repeated runs.

## Layout

| file | contents |
| --- | --- |
| `localsubspacead/detector.py` | `LocalSubspaceDetector`: fitting, patch scores, anomaly maps (core) |
| `localsubspacead/lpca.py` | `LocalPCA`: the mixture of local PCA subspaces (core) |
| `localsubspacead/partition.py` | the k-means partition of the support patches, torch or cuML (core) |
| `localsubspacead/scoring.py` | anomaly maps and image scores from patch scores (core) |
| `localsubspacead/model.py` | `LocalSubspaceAD`: the detector as a Lightning module for the experiments |
| `localsubspacead/extractor.py` | DINOv2 / DINOv3 patch features |
| `localsubspacead/data.py` | datasets, few-shot sampling, rotation augmentation |
| `localsubspacead/metrics.py`, `evaluation.py` | metrics and scoring per category and defect type |
| `localsubspacead/experiment.py` | the categories × shots × seeds grid, multi-GPU, tables |
| `localsubspacead/convert.py` | VisA and Real-IAD to the MVTec layout |

## License

Apache License 2.0; see [LICENSE](LICENSE).
