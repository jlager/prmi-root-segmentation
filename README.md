# PRMI Root Segmentation

Lightweight training and evaluation scripts for binary root segmentation on the PRMI dataset (https://doi.org/10.5061/dryad.2v6wwpzp4).

## Setup
- Install dependencies with `uv venv --python 3.12` and `uv sync` (reads from `pyproject.toml`).
- Activate the virtual environment with `source .venv/bin/activate`.
- Dataset layout: `data/PRMI_official/{train,val,test}/{images,masks_pixel_gt}/...` with `.jpg` images and `.png` masks (GT masks prefixed with `GT_`). Paths/extensions live in `config.py`.

## Training
- Configure backbone, tile size, and hyperparameters in `config.py`.
- Assumes torch device is 'mps' (Mac with M1/M2/...); change in `train.py` and `eval.py` if needed.
- Run `python train.py`. Logs write to `logs/log_model-<backbone>_tile-<size>.csv`; best checkpoints save to `checkpoints/`.

## Evaluation & Visuals
- After training, run `python eval.py` to:
  - Save the convergence plot to `results/convergence_<backbone>_ts<tile>.png` (learning rate, losses, Dice).
  - Save test-set prediction grids to `results/examples_<backbone>_ts<tile>.png` (image, ground truth, prediction).
  - Print per-species and overall Dice/IoU scores.

## Models
- UNet backbones via `segmentation_models_pytorch` (see `models.py`), driven by `config.py` choices.

## Sample Results
Evaluation results from a training run in the current configuration (see `eval.py`):
```
Species    | Dice   | IoU
----------------------------
Cotton     | 0.7421 | 0.6951
Papaya     | 0.6888 | 0.5586
Peanut     | 0.7606 | 0.6951
Sesame     | 0.5482 | 0.4825
Sunflower  | 0.7262 | 0.6687
----------------------------
Overall    | 0.7017 | 0.6369
```
