# EE443 Spring 2026 — Homework 2

Student ID: [REDACTED]

## Deliverables
- `ee443_hw2_p1.ipynb` — Problem 1: CNN on CIFAR-10 (baseline 56%, improved CNN 84.54% test accuracy)
- `ee443_hw2_p2.ipynb` — Problem 2: Animal sound classification (SVM & MLP, 5-fold CV)
- `ee443_hw2_p3.ipynb` — Problem 3: PyTorch MLP on MNIST (2nd model 97.87% test accuracy)
- `ee443_hw2_p4.ipynb` — Problem 5: Detection with Detectron2 (the handout labels this problem "Problem 5"; the instructor confirmed this is a typo — the problems are P1–P4)
- `hw2_ans.pdf` — Written answers for all problems (P1 a–h, P2 a–c, P3 a–c, P5 a–f, P6 a–d), including tables, learning curves, detection visualizations, and hand calculations.

## Note on Problem 5 (Detection)
`ee443_hw2_p4.ipynb` was executed end-to-end on Google Colab (T4 GPU) with Detectron2 built from
source, as instructed by the assignment handout; all cells carry their execution logs and outputs.
The detection visualizations in `hw2_ans.pdf` (Problem 5 section) are taken directly from this run:
Faster R-CNN R50-FPN for 5-(a)/(b) and R101-FPN 3x for the 5-(c) comparison. Detectron2 cannot be
installed on the local Windows machine, which is why this notebook was run on Colab while
Problems 1–3 were run locally.
