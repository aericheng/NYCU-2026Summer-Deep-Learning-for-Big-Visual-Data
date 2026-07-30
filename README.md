# EE443 Spring 2026 — Homework 2

Student ID: [REDACTED]

## Deliverables
- `ee443_hw2_p1.ipynb` — Problem 1: CNN on CIFAR-10 (baseline 56%, improved CNN 84.54% test accuracy)
- `ee443_hw2_p2.ipynb` — Problem 2: Animal sound classification (SVM & MLP, 5-fold CV)
- `ee443_hw2_p3.ipynb` — Problem 3: PyTorch MLP on MNIST (2nd model 97.87% test accuracy)
- `ee443_hw2_p4.ipynb` — Problem 5: Detection with Detectron2
- `hw2_ans.pdf` — Written answers for all problems (P1 a–h, P2 a–c, P3 a–c, P5 a–f, P6 a–d), including tables, learning curves, detection visualizations, and hand calculations.

## Note on Problem 5 (Detection)
`ee443_hw2_p4.ipynb` contains the complete Detectron2 code and is ready to run on Google Colab
(the notebook's own install cells set up Detectron2 there). Detectron2 could not be executed on the
local Windows machine, so the detection visualizations included in `hw2_ans.pdf` were produced with an
equivalent COCO-pretrained Faster R-CNN R50-FPN (torchvision).
