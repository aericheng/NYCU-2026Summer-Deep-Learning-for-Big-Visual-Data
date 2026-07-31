# EE443 Spring 2026 — Homework 2

Student ID: [REDACTED]

## Deliverables
- `ee443_hw2_p1.ipynb` — Problem 1: CNN on CIFAR-10 (baseline 56%, improved CNN 84.54% test accuracy)
- `ee443_hw2_p2.ipynb` — Problem 2: Animal sound classification (SVM & MLP, 5-fold CV)
- `ee443_hw2_p3.ipynb` — Problem 3: PyTorch MLP on MNIST (2nd model 97.87% test accuracy)
- `ee443_hw2_p4.ipynb` — Problem 5: Detection with Detectron2 (the handout labels this problem "Problem 5"; the instructor confirmed this is a typo — the problems are P1–P4)
- `hw2_ans.pdf` — Written answers for all problems (P1 a–h, P2 a–c, P3 a–c, P5 a–f, P6 a–d), including tables, learning curves, detection visualizations, and hand calculations.
- `experiments/` — Standalone scripts + results for an instructor-invited follow-up on Problem 2
  accuracy, run separately from `ee443_hw2_p2.ipynb` (see below)

## Note on `experiments/`
The instructor invited attempts to raise the Problem 2 (animal sound classification) accuracy
beyond the notebook's baseline. `baseline_repro.py` reproduces the notebook's exact baseline
(SVM rbf 0.3450, MLP h=100 0.3275: per-frame MFCC-13 features, `hop_length=100000`, no scaling),
and `best_pipeline.py` runs the improved pipeline end-to-end from raw audio (per-clip mean+std
pooled features, `StandardScaler` fit per fold, tuned hyperparameters) to reach SVM 0.7675, MLP
0.8100, and an exploratory LogisticRegression at 0.8175. `results.md` documents the full
step-by-step ladder and search protocol. Both scripts were run as standalone Python scripts,
kept separate from `ee443_hw2_p2.ipynb`, so the required 2-(a)/2-(b) notebook results are
unchanged; `hw2_ans.pdf` §2 reports these extended numbers in an added subsection. The scripts
need `librosa` (not required by the rest of the assignment; developed against a local conda
environment) and hardcode a local `DATA_DIR` pointing at the original development machine's copy
of `data/data/p2` — edit that path before re-running elsewhere.

## Note on Problem 5 (Detection)
`ee443_hw2_p4.ipynb` was executed end-to-end on Google Colab (T4 GPU) with Detectron2 built from
source, as instructed by the assignment handout; all cells carry their execution logs and outputs.
The detection visualizations in `hw2_ans.pdf` (Problem 5 section) are taken directly from this run:
Faster R-CNN R50-FPN for 5-(a)/(b) and R101-FPN 3x for the 5-(c) comparison. Detectron2 cannot be
installed on the local Windows machine, which is why this notebook was run on Colab while
Problems 1–3 were run locally.
