"""
Step 1: Reproduce the notebook's exact baseline (SVM rbf ~0.345, MLP h=100 ~0.3275)
using the SAME feature extraction (n_mfcc=13, hop_length=100000, per-frame samples,
NOT aggregated per file) and the SAME 5-fold protocol (leave-one-fold-out, each of the
5 provided 'fold' groups used once as validation).

This must match notebook cell-13..cell-19 logic exactly (no StandardScaler, no
hyperparameter changes) to confirm we have the correct starting point before trying
improvements.
"""
import os
import numpy as np
import pandas as pd
import librosa
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# NOTE: hardcoded local path from the original development machine; edit DATA_DIR
# to point at your own copy of data/data/p2 (annotations.csv + audio/) before re-running.
DATA_DIR = r"C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業\EE443_Spring_2026___Homework_2-20260723\HW2\data\data\p2"

df = pd.read_csv(os.path.join(DATA_DIR, "annotations.csv"))

n_mfcc = 13
hop_length = 100000

fold_data = {fold: {"x": [], "y": []} for fold in range(1, 6)}

for fold in range(1, 6):
    fold_df = df[df["fold"] == fold]
    for idx, row in fold_df.iterrows():
        wav_file = os.path.join(DATA_DIR, "audio", row["filename"])
        label = row["target"]
        data, sr = librosa.load(wav_file)
        mfcc = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
        mfcct = mfcc.T
        for mfcc_feat in mfcct:
            fold_data[fold]["x"].append(mfcc_feat)
            fold_data[fold]["y"].append(label)

for fold in range(1, 6):
    fold_data[fold]["x"] = np.array(fold_data[fold]["x"])
    fold_data[fold]["y"] = np.array(fold_data[fold]["y"])
    print(f"Fold {fold} - x shape: {fold_data[fold]['x'].shape}, y shape: {fold_data[fold]['y'].shape}")

# cache to npz so later experiment scripts don't need to redo audio loading for THIS
# exact feature config
np.savez(
    os.path.join(os.path.dirname(__file__), "baseline_frame_features.npz"),
    **{f"x{f}": fold_data[f]["x"] for f in range(1, 6)},
    **{f"y{f}": fold_data[f]["y"] for f in range(1, 6)},
)

print("\n=== SVM rbf (exact notebook config) ===")
val_scores = []
for test_fold in range(1, 6):
    train_folds = [f for f in range(1, 6) if f != test_fold]
    train_x = np.concatenate([fold_data[f]["x"] for f in train_folds])
    train_y = np.concatenate([fold_data[f]["y"] for f in train_folds])
    val_x = fold_data[test_fold]["x"]
    val_y = fold_data[test_fold]["y"]

    clf = SVC(kernel="rbf")
    clf.fit(train_x, train_y)
    val_score = clf.score(val_x, val_y)
    val_scores.append(val_score)
    print(f"Fold {test_fold}: val acc = {val_score:.4f}")

print(f"SVM rbf avg val acc: {np.mean(val_scores):.4f} (notebook reports 0.3450)")

print("\n=== MLP hidden=100 (exact notebook config) ===")
val_scores_mlp = []
for test_fold in range(1, 6):
    train_folds = [f for f in range(1, 6) if f != test_fold]
    train_x = np.concatenate([fold_data[f]["x"] for f in train_folds])
    train_y = np.concatenate([fold_data[f]["y"] for f in train_folds])
    val_x = fold_data[test_fold]["x"]
    val_y = fold_data[test_fold]["y"]

    clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)
    clf.fit(train_x, train_y)
    val_score = clf.score(val_x, val_y)
    val_scores_mlp.append(val_score)
    print(f"Fold {test_fold}: val acc = {val_score:.4f}")

print(f"MLP h=100 avg val acc: {np.mean(val_scores_mlp):.4f} (notebook reports 0.3275)")
