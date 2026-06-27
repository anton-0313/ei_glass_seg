# RGB-P Glass Segmentation Reproducibility Package

This package was assembled from the SeeTaCloud instance:

- Remote source directory: `/root/autodl-tmp/ei_glass_seg`
- Snapshot date: 2026-06-27

It contains the lightweight code, scripts, logs, summaries, and representative
figures for an RGB-polarization glass segmentation experiment. The package is
intended for local inspection and GitHub archiving; it is not a full remote
machine backup.

## Included Contents

- `src/`: training, evaluation, summarization, boundary analysis, and
  qualitative-figure scripts.
- `run_*.sh` and `start_paper_sweep.sh`: shell entry points used on the remote
  instance.
- `requirements.txt`: minimal Python dependency list from the remote project.
- `runs/`, `runs_rigorous/`, `runs_rigorous_smoke/`: metrics, arguments,
  splits, and completion markers. Model checkpoints (`*.pt`) are excluded.
- `results/` and `results_rigorous/`: result summaries, boundary metrics, and
  representative qualitative paper figures. The large `progress_snapshot.tgz`
  file is excluded.
- `logs/`: lightweight experiment logs. PID files are excluded.
- `README.original_remote.md`: the original short README from the instance.
- `FILE_MANIFEST.txt`: file list and sizes for this packaged snapshot.

## Excluded Contents

The following files were deliberately not included:

- `data/train.zip` (~12 GB)
- `data/test.zip` (~4.7 GB)
- Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`)
- `results/progress_snapshot.tgz` (~260 MB)
- Python caches (`__pycache__/`, `*.pyc`)
- Runtime PID files

This keeps the package focused on reproducibility and review while avoiding
large datasets and regenerable training artifacts.

## Dataset Layout

The training code reads directly from zipped datasets. Place the original data
archives here before running experiments:

```text
data/
  train.zip
  test.zip
```

Each zip is expected to contain grouped files with names ending in:

- `image/*_rgb.tiff`
- `aolp/*_aolp.tiff`
- `dolp/*_dolp.tiff`
- `mask/*_mask.png`
- optional `edge/*_edge.png`
- optional `reflection/*_reflection.png`

Use the dataset checker after placing the zips:

```bash
python src/check_zip_dataset.py
```

## Environment

The original `requirements.txt` lists:

```text
numpy
pillow
tqdm
```

The scripts also import PyTorch. A practical environment is:

```bash
pip install torch torchvision numpy pillow tqdm
```

## Main Experiment Entrypoints

Quick smoke run:

```bash
bash run_quick_sweep.sh
```

Original paper-style sweep:

```bash
bash run_paper_sweep.sh
```

Rigorous sweep:

```bash
bash run_rigorous_sweep.sh
```

UNet++ follow-up after the rigorous sweep:

```bash
bash run_unetpp_after_rigorous.sh
```

The core training scripts can also be called directly:

```bash
python src/train_zip_unet.py --experiment rgb --epochs 30
python src/train_zip_unet.py --experiment rgb_p --epochs 30
python src/train_zip_unet.py --experiment rgb_p_edge --epochs 30
python src/train_zip_unet.py --experiment full --epochs 30
```

Rigorous variants are implemented in `src/train_rigorous_unet.py`:

- `rgb`
- `rgb_unetpp`
- `rgb_p`
- `rgb_p_rgb_edge`
- `rgb_p_polar_edge`
- `full`

## Existing Result Summaries

The lightweight summaries from the remote instance are included.

Initial sweep summary:

- `results/summary.csv`

Best IoU values in that summary:

- `rgb`: 0.5964
- `rgb_p`: 0.6036
- `rgb_p_edge`: 0.6150
- `full`: 0.6103

Rigorous sweep summary:

- `results_rigorous/summary.csv`

Test IoU values in that summary:

- `rgb`: 0.5261
- `rgb_unetpp`: 0.5133
- `rgb_p`: 0.5561
- `rgb_p_rgb_edge`: 0.5579
- `rgb_p_polar_edge`: 0.5643
- `full`: 0.5696

Boundary analysis:

- `results_rigorous/boundary_metrics/boundary_metrics_summary.csv`
- `results_rigorous/boundary_metrics/paired_edge_comparison_test.csv`

The paired test reports that `RGB-P+PolarEdge` improves IoU over
`RGB-P+RGB/Sobel` by about `+0.0122` on 1304 test samples in this snapshot.

## Representative Figures

Representative qualitative figures are included under:

- `results/qualitative/`
- `results/qualitative_boundary/`
- `results/qualitative_test/`
- `results_rigorous/qualitative_paper/`
- `results_rigorous/boundary_metrics/`

Key paper-style grids include:

- `results_rigorous/qualitative_paper/figure1_polar_cues_grid.png`
- `results_rigorous/qualitative_paper/figure2_prediction_grid.png`
- `results_rigorous/boundary_metrics/failure_cases_full.png`

## Notes

- This package preserves experiment evidence but omits trained checkpoints.
  Re-run the scripts if model weights are needed.
- The original data archives remain on the remote instance unless separately
  downloaded or backed up.
- If pushing to GitHub, keep the same exclusions for dataset archives,
  checkpoints, and large progress snapshots.

