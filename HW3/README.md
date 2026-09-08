# EE443 Spring 2026 — Homework 3

Student ID: [REDACTED]

## Deliverables
- `hw3_p1.ipynb` — Problem 1: U-Net semantic segmentation on Mini CelebA Mask
  (baseline AP 0.6763, improved 3-level U-Net + Dice loss AP 0.9344)
- `hw3_p2.ipynb` — Problem 2(a): DCGAN on mini-CelebA faces (30 epochs, batch_size=64)
- `experiments/` — Standalone scripts + saved outputs for Problem 2(b) and 2(c),
  run separately from the main notebook (see below)
- `hw3_ans.pdf` — Written answers for all problems (P1 a–g, P2 a–e, P3 a–f),
  including tables, learning curves, and generated-sample figures

## Note on `experiments/`
Problems 2-(b) (batch size 4 vs. 256 ablation) and 2-(c) (DCGAN on a
self-chosen dataset, CIFAR-10) were run as standalone Python scripts
(`run_batchsize_experiment.py`, `run_custom_dataset_gan.py`) rather than
inside `hw3_p2.ipynb`, to keep long GPU runs out of the interactive notebook.
Both scripts import shared model/training code from `dcgan_common.py`. Their
outputs (loss curves, sample grids, per-run JSON stats) are committed here and
are what `hw3_ans.pdf` §2-(b)/2-(c) report. Note: these two scripts hardcode
local dataset paths from the original development machine; edit `DATAROOT` /
`CIFAR_ROOT` before re-running them elsewhere.

## Problem 3
Instance segmentation / RoIAlign is a written and calculation problem with
no accompanying notebook; see `hw3_ans.pdf` §3.

## Environment
Run locally on Windows 11 (Python 3.11, PyTorch 2.7.1+cu118) with an NVIDIA
GeForce RTX 5070 Ti GPU.
