# HW2 Problem 1-(c) — CIFAR-10 CNN improvement (84.54% → 94.0%, 3-seed stable)

These experiments were first run **standalone**, so that `ee443_hw2_p1.ipynb` stayed untouched while
the search was in progress. Once the winning configuration was found and validated over 3 seeds, it
was **integrated into the notebook's own 1-(c) section**, and the notebook was re-executed end to
end — see §7 below for the resulting in-notebook numbers. All scripts and logs live in this folder.
Data reused from the notebook's own copy at `HW2/data` (torchvision CIFAR-10, already downloaded —
no re-download needed).

Hardware: NVIDIA GeForce RTX 5070 Ti (16 GB), Store Python 3.11.9, torch 2.7.1+cu118
(sm_120 not natively supported by this torch build; runs fine via PTX JIT — first epoch of any
new process is slower due to one-time kernel JIT compile, steady-state timings below are post-warmup).

## 1. Baseline reproduction (exact protocol of the *original* 1-(c) submission)

The starting point being reproduced here is the **original** `TODO 1-c` cell (the old `Better_CNN`,
before this improvement was integrated): 3× (Conv3x3-BN-ReLU ×2 + MaxPool) blocks (32/64/128
channels) + Dropout(0.25) after each block, FC head 128·4·4→256 (BN+ReLU+Dropout 0.5)→10, 815,530
parameters. Training: SGD(lr=0.03, momentum=0.7), no weight decay, batch_size=256, up to 60 epochs,
early_stop patience=20 on validation loss, **no normalization, no data augmentation**
(`transforms.ToTensor()` only). That version's `config['seed']` key was never actually consumed
by `torch.manual_seed(...)` anywhere in the notebook, so the original 84.54% has no fixed seed;
our reproduction fixes seeds only for our own run-to-run reproducibility.

| Run | Protocol | Epochs run | Test acc |
|---|---|---|---|
| Original 1-(c) submission (old `Better_CNN`, superseded) | as above | 58/60 (early-stopped) | **84.54%** |
| `rung0a_baseline_exact` (this repro, seed=5201314) | identical protocol | 60/60 | **85.50%** |

Reproduction within the required ±1% tolerance (Δ=+0.96pp — consistent with the notebook's
unfixed random train/valid split and weight init).

## 2. Improvement ladder

Each rung adds **one** change on top of the previous rung; all other settings held fixed within
each phase (see the exact CLI args logged in `log_<tag>.txt` / `results.jsonl`). Rungs 0b–3 keep
the notebook's original SGD(lr=0.03, momentum=0.7, no schedule) recipe fixed at **40 epochs** (a
shorter, matched-budget anchor distinct from the 60-epoch exact reproduction above) so that the
preprocessing/architecture deltas are isolated cleanly; rungs 4–6 then change the training recipe
itself (schedule/optimizer/regularization/epoch budget), again one axis at a time.

| # | Change added | Model | Epochs | Test acc | Δ vs prev | Time |
|---|---|---|---|---|---|---|
| 0a | *(reference)* exact reproduction of the original 1-(c) submission | Better_CNN (old) | 60 | 85.50% | — | 228s |
| 0b | matched-budget anchor (no norm/aug) | Better_CNN (old) | 40 | 84.62% | — | 92s |
| 1 | + normalization (CIFAR mean/std) | Better_CNN (old) | 40 | 84.89% | +0.27pp | 95s |
| 2 | + augmentation (RandomCrop(32,pad=4) + HFlip) | Better_CNN (old) | 40 | 85.43% | +0.54pp | 96s |
| 3 | + **architecture**: ResNet-18 (CIFAR stem, from scratch) | ResNet18 | 40 | 89.87% | **+4.44pp** | 644s |
| 4 | + **schedule**: cosine LR + 3ep warmup, SGD mom=0.9 nesterov, wd=5e-4, lr=0.1 | ResNet18 | 40 | 92.86% | **+2.99pp** | 647s |
| 5 | + **regularization**: label smoothing 0.1 | ResNet18 | 40 | 93.01% | +0.15pp | 647s |
| 6 | scale epochs to the ~25 min time budget | ResNet18 | 90 | **94.37%** | +1.36pp | 1436s (23.9 min) |

![ladder bar chart](ladder_bar_chart.png)

Biggest single levers: swapping architecture to a from-scratch CIFAR ResNet-18 (+4.44pp) and
adding a cosine LR schedule with warmup + tuned momentum/weight decay (+2.99pp). Normalization
and standard augmentation alone are worth relatively little on the *original* small CNN/short
schedule (+0.27pp, +0.54pp) — their main value shows up combined with the longer, better-scheduled
ResNet-18 training in rung 6.

Training curves: `curve_baseline_rung0a.png` (rung 0a) and `curve_final_rung6.png` (rung 6).

## 3. Final "best" configuration (rung 6 / `best_model.py`)

- **Architecture**: ResNet-18 for CIFAR (3×3 stem, no initial max-pool/stride, 4 stages ×2
  BasicBlocks, widths 64/128/256/512, global-avg-pool → FC). 11,173,962 parameters.
  Trained fully from scratch — **no pretrained weights, no external data**.
- **Data**: CIFAR-10 only. Train-time: `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()` +
  `ToTensor()` + `Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2470,0.2435,0.2616))`. Eval-time:
  `ToTensor()` + `Normalize(...)` only. Train/valid split: same 80/20 `random_split` protocol as
  the notebook (seed fixed at 5201314 for reproducibility across our runs).
- **Optimizer/schedule**: SGD(lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4);
  LR = linear warmup for 3 epochs → cosine decay to 0 over the remaining epochs.
  `CrossEntropyLoss(label_smoothing=0.1)`. Batch size 256, AMP (mixed precision) enabled.
- **Epochs**: 90 (chosen to fit the ~25-minute single-run budget on the RTX 5070 Ti).

## 4. Stability validation — 3 seeds, full 90-epoch config

Same config as rung 6 above; only the model-init/training-randomness seed (`--seed`) varies —
the train/valid split seed is held fixed (5201314) across all three so all three seeds train and
validate on the exact same data partition.

| Seed | Test acc | Best valid acc | Epochs | Wall time |
|---|---|---|---|---|
| 5201314 | 94.37% | 94.46% | 90/90 | 1436s (23.9 min) |
| 20260731 | 93.99% | 94.38% | 90/90 | 1436s (23.9 min) |
| 777 | 93.97% | 94.70% | 90/90 | 1433s (23.9 min) |

**Mean ± std: 94.11% ± 0.19%** (population std; sample std 0.23%). **All three seeds pass the
>92% bar** (margin of +1.97pp to +2.37pp above the 92% threshold) — the improved configuration is
confirmed stable, not a lucky single seed. See `results.jsonl` for the machine-readable source
of truth and `log_rung6_seed20260731.txt` / `log_rung6_seed777.txt` for full per-epoch logs.

## 5. Timing: num_workers=0 vs >0

Measured with the exact rung-6 architecture + augmentation/normalization pipeline:

| num_workers | Steady-state time/epoch | 90 epochs (extrapolated) |
|---|---|---|
| 4 (used for all ladder/seed runs above) | ~15.9–16.2 s | ~1436–1458s (~24 min) |
| 0 (required inside a notebook / ipykernel process) | ~19.6 s (measured on a 3-epoch probe, same model+pipeline) | ~1764s (~29.4 min) |

`num_workers=0` still completes in acceptable time; if a strict ≤25-min budget is required with
`num_workers=0` (e.g. to run this recipe as-is inside the notebook's ipykernel process, which
cannot use worker subprocesses), drop to ~75 epochs (~24.5 min at nw=0) — accuracy there is only
marginally below the 90-epoch number (still comfortably >92% based on the rung-6 learning curve,
which was already >93.5% valid acc by epoch 60).

## 6. Class-wise accuracy (best model, seed 5201314, rung 6 checkpoint)

Overall test accuracy: 94.37%

| Class | Accuracy |
|---|---|
| plane | 95.4% |
| car   | 96.9% |
| bird  | 93.3% |
| cat   | 87.6% |
| deer  | 96.4% |
| dog   | 89.8% |
| frog  | 96.1% |
| horse | 95.6% |
| ship  | 96.1% |
| truck | 96.5% |

Cat/dog remain the hardest classes (consistent with the baseline notebook's own class-wise
table and with the CIFAR-10 literature generally — these two classes are the most visually
confusable pair in the dataset).

## 7. Integration back into `ee443_hw2_p1.ipynb`

After the 3-seed validation above, the rung-6 configuration was written into the notebook's own
1-(c) cells (model definition + training cell; the 1-(a)/1-(b) baseline cells, their `ToTensor()`-only
transforms and loaders, and the 1-(d)–1-(h) written answers were left untouched — the 1-(c) section
builds its own transforms and loaders). The whole notebook was then re-executed headless with
`jupyter nbconvert --to notebook --execute --inplace`.

| Quantity | Original submission | After integration |
|---|---|---|
| 1-(c) improved model | `Better_CNN`, VGG-style, 815,530 params | `Better_CNN` = CIFAR ResNet-18, 11,173,962 params |
| 1-(c) test accuracy | 84.54% | **94.03%** |
| 1-(a) baseline test accuracy | 56% | 58% |

The 1-(a) baseline number moved because `random_split` in the baseline cell has no fixed generator
seed, so every execution of the notebook draws a different 80/20 train/valid split; nothing about
the baseline model or its training was changed.

The in-notebook 94.03% sits inside the 3-seed band measured in §4 (94.11% ± 0.19%). It is not
bit-identical to the 94.37% of the standalone rung-6 run because the notebook must use
`num_workers=0` (an ipykernel process cannot spawn dataloader workers), which yields a different
augmentation RNG stream.

## Files in this folder

- `common.py` — shared data/model/training library used by all experiment scripts.
- `run_experiment.py` — generic CLI runner for one ladder rung (used for all rows in §2 and §4).
- `run_ladder_0b_to_5.sh`, `run_seeds.sh` — the exact batch commands used to produce this table.
- `results.jsonl` — one JSON line per run (machine-readable source of truth for every number above).
- `log_<tag>.txt` — full per-epoch training log for each run.
- `run_*.stdout.txt` — raw console transcripts of the batch runs above.
- `best_model.py` — complete, standalone, rerunnable script for the final config (§3):
  architecture + training + evaluation + class-wise accuracy table in one file.
- `compute_classwise.py`, `plot_curves.py` — helper scripts used to produce §6 and the PNGs.
- `curve_baseline_rung0a.png`, `curve_final_rung6.png`, `ladder_bar_chart.png` — training curves.
The `.pt` checkpoints (best-valid-acc epoch of each seed run, ~43 MB each) are **not committed** —
they are reproducible by re-running `best_model.py` / `run_seeds.sh`.

Note on paths: `best_model.py` and `common.py` hardcode `DATA_ROOT` / the shell scripts hardcode a
`cd` to the original development machine's scratch directory. Edit those before re-running elsewhere
(same convention as the Problem 2 scripts one level up).
