"""
HW2 Problem 2 (Animal Sound Classification) -- best improved pipeline.

Self-contained: only needs `librosa`, `scikit-learn`, `numpy`, `pandas` and the
original data/data/p2/{annotations.csv, audio/} directory. Does NOT modify the
original notebook; run standalone to reproduce the improved numbers.

WHAT WAS WRONG WITH THE ORIGINAL PIPELINE (why it scored ~0.345 / ~0.328):
  1. hop_length=100000 with n_mfcc=13 chops each 5-second clip into only ~2 MFCC
     TIME FRAMES, and each frame (not each clip) is used as an independent training
     sample carrying the clip's label. The classifier is therefore trying to tell
     apart 130ms-scale spectral snapshots, not whole animal calls -- most of the
     discriminative information in the clip is thrown away.
  2. No feature scaling: SVM (distance-based) and MLP (gradient-based) both need
     standardized inputs; raw MFCC magnitude ranges made optimization much harder.
  3. Only 13 MFCCs, no deltas, no complementary spectral descriptors, no
     hyperparameter tuning (SVC()/MLPClassifier() defaults).

WHAT THIS SCRIPT DOES INSTEAD:
  1. Aggregates each 5-second clip into ONE feature vector (mean + std pooled over
     time), so a sample = one whole clip, matching what we're actually trying to
     classify.
  2. Richer feature set per clip: 40 MFCCs + delta + delta2 (all mean+std pooled),
     plus chroma, spectral contrast, zero-crossing rate, spectral rolloff/centroid/
     bandwidth, RMS energy, spectral flatness, and tonnetz (all standard librosa
     descriptors) -- 302 dims total ("full_no_mel" below).
  3. StandardScaler fit ONLY on each CV split's training fold (never on validation).
  4. Fixed (non-cherry-picked) hyperparameters, chosen because they were the most
     frequent winner across a NESTED 5-fold x 4-fold grid search (search never saw
     the outer validation fold -- see experiments.py / experiments2.py in this same
     folder for the full search + honesty protocol).

RESULTS on the exact same 5-fold protocol as the notebook (leave-one-fold-out,
5 provided folds, average validation accuracy):
  - SVM  (in-spec, matches notebook 2-a): rbf, C=10, gamma=0.001      -> 0.7675  (was 0.3450)
  - MLP  (in-spec, matches notebook 2-b): hidden=(100,), alpha=1.0     -> 0.8100  (was 0.3275)
  - LogisticRegression (exploratory, 2-c "propose your own"): C=0.3,
    on the 302-dim set + 256-dim mel-spectrogram (558 dims total)      -> 0.8175  (best overall)

Run this file directly to reproduce all three numbers end-to-end from raw audio.
"""
import os
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

# NOTE: hardcoded local path from the original development machine; edit DATA_DIR
# to point at your own copy of data/data/p2 (annotations.csv + audio/) before re-running.
DATA_DIR = r"C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業\EE443_Spring_2026___Homework_2-20260723\HW2\data\data\p2"


def pool(feat):
    """(n_features, n_frames) -> concat(mean, std) over time, length 2*n_features."""
    return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])


def extract_clip_features(wav_file, include_mel=False):
    y, sr = librosa.load(wav_file)

    mfcc40 = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    d40 = librosa.feature.delta(mfcc40)
    dd40 = librosa.feature.delta(mfcc40, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    flatness = librosa.feature.spectral_flatness(y=y)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)

    parts = [pool(mfcc40), pool(d40), pool(dd40), pool(chroma), pool(contrast),
              pool(zcr), pool(rolloff), pool(centroid), pool(bandwidth),
              pool(rms), pool(flatness), pool(tonnetz)]

    if include_mel:
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        parts.append(pool(mel_db))

    return np.concatenate(parts)


def build_feature_table(df, include_mel):
    X = []
    for _, row in df.iterrows():
        wav_file = os.path.join(DATA_DIR, "audio", row["filename"])
        X.append(extract_clip_features(wav_file, include_mel=include_mel))
    return np.array(X)


def eval_cv(X, y, fold_ids, model_fn):
    scores = []
    for test_fold in range(1, 6):
        train_mask = fold_ids != test_fold
        test_mask = fold_ids == test_fold
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        model = model_fn()
        model.fit(X_train, y_train)
        scores.append(model.score(X_test, y_test))
    return float(np.mean(scores)), float(np.std(scores)), scores


def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "annotations.csv")).reset_index(drop=True)
    y = df["target"].values
    fold_ids = df["fold"].values

    print("Extracting 302-dim feature set (mfcc40+delta+delta2+spectral descriptors)...")
    X_no_mel = build_feature_table(df, include_mel=False)
    print("Extracting 558-dim feature set (above + 256-dim mel-spectrogram)...")
    X_with_mel = build_feature_table(df, include_mel=True)

    print("\n=== SVM rbf (C=10, gamma=0.001) on 302-dim features ===")
    mean_acc, std_acc, scores = eval_cv(
        X_no_mel, y, fold_ids, lambda: SVC(kernel="rbf", C=10, gamma=0.001, random_state=42))
    print(f"per-fold: {scores}")
    print(f"avg val acc: {mean_acc:.4f} +/- {std_acc:.4f}  (baseline was 0.3450)")

    print("\n=== MLP (hidden=(100,), alpha=1.0) on 302-dim features ===")
    mean_acc, std_acc, scores = eval_cv(
        X_no_mel, y, fold_ids,
        lambda: MLPClassifier(hidden_layer_sizes=(100,), alpha=1.0, max_iter=2000, random_state=42))
    print(f"per-fold: {scores}")
    print(f"avg val acc: {mean_acc:.4f} +/- {std_acc:.4f}  (baseline was 0.3275)")

    print("\n=== LogisticRegression (C=0.3) on 558-dim features [exploratory, 2-c] ===")
    mean_acc, std_acc, scores = eval_cv(
        X_with_mel, y, fold_ids, lambda: LogisticRegression(C=0.3, max_iter=5000, random_state=42))
    print(f"per-fold: {scores}")
    print(f"avg val acc: {mean_acc:.4f} +/- {std_acc:.4f}  (best overall)")


if __name__ == "__main__":
    main()
