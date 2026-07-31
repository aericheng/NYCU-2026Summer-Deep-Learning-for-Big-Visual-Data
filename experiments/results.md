# HW2 Problem 2 improvement ladder (5-fold CV, same protocol as notebook)

## Summary (final recommendation, verified in best_pipeline.py end-to-end from raw audio)

| Model | Baseline (notebook) | Best found | Gain | Config |
|---|---|---|---|---|
| SVM  | 0.3450 | **0.7675** | +0.4225 | rbf, C=10, gamma=0.001, on 302-dim per-clip feature set (see below) |
| MLP  | 0.3275 | **0.8100** | +0.4825 | hidden_layer_sizes=(100,), alpha=1.0, no early_stopping, same 302-dim features |
| LogisticRegression (exploratory, 2-c) | n/a | **0.8175** | n/a | C=0.3 (also 0.1/1.0, all tie), on 558-dim features (302-dim set + 256-dim mel-spectrogram) |

**302-dim feature set** = per-clip (not per-frame) pooling: for each 5s clip, compute
mfcc40 + delta + delta2, chroma, spectral contrast, zero-crossing rate, spectral
rolloff/centroid/bandwidth, RMS energy, spectral flatness, tonnetz -- each pooled to
mean+std over time, then StandardScaler fit per-CV-fold (train only).

**Root cause of the low baseline**: `hop_length=100000` with only `n_mfcc=13` splits
each clip into ~2 MFCC time frames and trains on individual frames (not whole clips)
with no feature scaling -- most of the discriminative signal in each 5s clip was
being thrown away. Aggregating to one feature vector per clip + scaling + richer
features + tuned regularization closes almost all of that gap.

Baseline reproduced exactly: SVM rbf = 0.3450, MLP h=100 = 0.3275 (per-frame features, hop_length=100000, n_mfcc=13, no scaler; see baseline_repro.py)

| Step | Description | Val Acc (mean) | Std | Notes |
|---|---|---|---|---|
| 0a | per-CLIP mfcc13-mean, SVM rbf default, NO scaler | 0.4050 | 0.0731 | sanity check: aggregating frames into 1 vector/clip, before any tuning |
| 1 | per-CLIP mfcc13-mean, SVM rbf default, + StandardScaler | 0.5825 | 0.0678 |  |
| 2 | mfcc13 mean+std (26-d), SVM rbf default, + scaler | 0.6775 | 0.0599 |  |
| 3 | mfcc40 mean+std (80-d), SVM rbf default, + scaler | 0.6675 | 0.0281 |  |
| 4 | mfcc40+delta+delta2 mean+std (240-d), SVM rbf default, + scaler | 0.6275 | 0.0278 |  |
| 5 | full_no_mel (302-d: mfcc40+d+dd+chroma+contrast+zcr+rolloff+centroid+bandwidth+rms+flatness+tonnetz), SVM rbf default, + scaler | 0.6750 | 0.0379 |  |
| 5b | full_with_mel (558-d, adds 256-d melspec_db), SVM rbf default, + scaler | 0.7050 | 0.0269 |  |
| 5-mlp | full_no_mel, MLP h=100 default, + scaler | 0.7300 | 0.0281 |  |
| 6 | SVM rbf, nested GridSearchCV(C,gamma) on mfcc40_delta_full | 0.6900 | 0.0184 | best_params per fold: [{'C': 100, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 100, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}] |
| 6 | SVM rbf, nested GridSearchCV(C,gamma) on full_no_mel | 0.7675 | 0.0203 | best_params per fold: [{'C': 100, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 100, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}] |
| 6b | SVM (kernel+C+gamma+degree) nested GridSearchCV on full_no_mel | 0.7650 | 0.0289 | best_params per fold: [{'C': 0.01, 'kernel': 'linear'}, {'C': 100, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}, {'C': 0.01, 'kernel': 'linear'}, {'C': 10, 'gamma': 0.001, 'kernel': 'rbf'}] |
| 7 | MLP nested GridSearchCV(hidden_layer_sizes,alpha) + early_stopping on mfcc40_delta_full | 0.6225 | 0.0477 | best_params per fold: [{'alpha': 0.1, 'hidden_layer_sizes': (200, 100)}, {'alpha': 0.0001, 'hidden_layer_sizes': (200,)}, {'alpha': 0.1, 'hidden_layer_sizes': (100,)}, {'alpha': 0.1, 'hidden_layer_sizes': (100,)}, {'alpha': 0.0001, 'hidden_layer_sizes': (100,)}] |
| 7 | MLP nested GridSearchCV(hidden_layer_sizes,alpha) + early_stopping on full_no_mel | 0.6975 | 0.0382 | best_params per fold: [{'alpha': 0.0001, 'hidden_layer_sizes': (200,)}, {'alpha': 0.01, 'hidden_layer_sizes': (200,)}, {'alpha': 0.0001, 'hidden_layer_sizes': (200,)}, {'alpha': 0.1, 'hidden_layer_sizes': (200,)}, {'alpha': 0.0001, 'hidden_layer_sizes': (200,)}] |
| 8a | RandomForest(n_estimators=500) on full_no_mel, + scaler | 0.7275 | 0.0310 | reference point (not SVM/MLP) |
| 8b | GradientBoosting(default) on full_no_mel, + scaler | 0.6725 | 0.0320 | reference point (not SVM/MLP) |
| 8c | LogisticRegression on full_no_mel, + scaler | 0.7975 | 0.0339 | reference point |
| 8d | KNN(k=7) on full_no_mel, + scaler | 0.5475 | 0.0470 | reference point |
| 9 | Soft-voting ensemble (SVM+MLP+RF, fixed hyperparams) on full_no_mel, + scaler | 0.7475 | 0.0215 |  |

## Round 2 (chasing further gains)

| Step | Description | Val Acc (mean) | Std | Notes |
|---|---|---|---|---|
| 10 | LogisticRegression nested GridSearchCV(C) on full_no_mel | 0.7950 | 0.0332 | best C per fold: [10, 0.3, 0.3, 3, 10] |
| 10 | LogisticRegression nested GridSearchCV(C) on full_with_mel | 0.8175 | 0.0170 | best C per fold: [0.1, 0.3, 1, 1, 3] |
| 11 | MLP nested GridSearchCV(hidden,alpha) NO early_stopping on full_no_mel | 0.8050 | 0.0203 | best per fold: [{'alpha': 0.3, 'hidden_layer_sizes': (100,)}, {'alpha': 1.0, 'hidden_layer_sizes': (100, 50)}, {'alpha': 1.0, 'hidden_layer_sizes': (100,)}, {'alpha': 1.0, 'hidden_layer_sizes': (200,)}, {'alpha': 1.0, 'hidden_layer_sizes': (100, 50)}] |
| 11 | MLP nested GridSearchCV(hidden,alpha) NO early_stopping on full_with_mel | 0.8050 | 0.0269 | best per fold: [{'alpha': 0.1, 'hidden_layer_sizes': (200,)}, {'alpha': 0.3, 'hidden_layer_sizes': (100, 50)}, {'alpha': 0.3, 'hidden_layer_sizes': (100,)}, {'alpha': 1.0, 'hidden_layer_sizes': (100, 50)}, {'alpha': 0.3, 'hidden_layer_sizes': (100, 50)}] |
| 12 | PCA(30)+SVM(rbf,C=10) on full_with_mel | 0.6925 | 0.0170 |  |
| 12 | PCA(50)+SVM(rbf,C=10) on full_with_mel | 0.7025 | 0.0184 |  |
| 12 | PCA(100)+SVM(rbf,C=10) on full_with_mel | 0.7225 | 0.0366 |  |
| 13a | Soft-voting ensemble (LR C=0.1 + SVM rbf C=10,g=0.001 + MLP h100) on full_no_mel | 0.7875 | 0.0112 |  |
| 13b | Soft-voting ensemble (LR+SVM+MLP+RF) on full_no_mel | 0.7950 | 0.0127 |  |
| 13a | Soft-voting ensemble (LR C=0.1 + SVM rbf C=10,g=0.001 + MLP h100) on full_with_mel | 0.7875 | 0.0354 |  |
| 13b | Soft-voting ensemble (LR+SVM+MLP+RF) on full_with_mel | 0.7900 | 0.0348 |  |

## Round 3 (fixed, non-cherry-picked hyperparameters -- honest deliverable numbers)

| Step | Description | Val Acc (mean) | Std | Notes |
|---|---|---|---|---|
| F-MLP | FIXED MLP h=(100,) alpha=1.0 no early_stopping on full_no_mel | 0.8100 | 0.0215 | per-fold: [0.8125, 0.825, 0.8, 0.8375, 0.775] |
| F-MLP | FIXED MLP h=(100,) alpha=1.0 no early_stopping on full_with_mel | 0.8025 | 0.0200 | per-fold: [0.825, 0.7875, 0.775, 0.825, 0.8] |
| F-LR | FIXED LogisticRegression C=0.1 on full_no_mel | 0.7900 | 0.0320 | per-fold: [0.7625, 0.8125, 0.7875, 0.8375, 0.75] |
| F-LR | FIXED LogisticRegression C=0.1 on full_with_mel | 0.8175 | 0.0170 | per-fold: [0.8375, 0.825, 0.7875, 0.8125, 0.825] |
| F-LR | FIXED LogisticRegression C=0.3 on full_no_mel | 0.7950 | 0.0332 | per-fold: [0.7625, 0.8125, 0.8125, 0.8375, 0.75] |
| F-LR | FIXED LogisticRegression C=0.3 on full_with_mel | 0.8175 | 0.0170 | per-fold: [0.8375, 0.8, 0.8, 0.8125, 0.8375] |
| F-LR | FIXED LogisticRegression C=1.0 on full_no_mel | 0.7975 | 0.0339 | per-fold: [0.775, 0.8125, 0.8, 0.85, 0.75] |
| F-LR | FIXED LogisticRegression C=1.0 on full_with_mel | 0.8175 | 0.0170 | per-fold: [0.8375, 0.8, 0.8, 0.8125, 0.8375] |
| F-SVM | FIXED SVM rbf C=10 gamma=0.001 on full_no_mel | 0.7675 | 0.0203 | per-fold: [0.7625, 0.775, 0.7375, 0.7625, 0.8] |
| F-SVM | FIXED SVM rbf C=10 gamma=0.001 on full_with_mel | 0.7600 | 0.0289 | per-fold: [0.75, 0.75, 0.725, 0.7625, 0.8125] |
