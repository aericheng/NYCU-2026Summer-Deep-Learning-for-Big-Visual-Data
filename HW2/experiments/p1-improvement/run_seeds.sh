#!/bin/bash
set -e
cd "C:/Users/user/AppData/Local/Temp/claude/C--Users-user-Desktop-NYCU-----------/78ce1339-e92f-498f-917a-c740c229eb60/scratchpad/hw2-p1-improve"

echo "### seed run 2 (seed=20260731) ###"
python run_experiment.py --tag rung6_seed20260731 --model resnet18 \
  --augment 1 --normalize 1 --epochs 90 --lr 0.1 --momentum 0.9 --weight_decay 5e-4 \
  --label_smoothing 0.1 --schedule cosine --warmup_epochs 3 --early_stop 0 --num_workers 4 \
  --seed 20260731 --split_seed 5201314 --save_ckpt 1

echo "### seed run 3 (seed=777) ###"
python run_experiment.py --tag rung6_seed777 --model resnet18 \
  --augment 1 --normalize 1 --epochs 90 --lr 0.1 --momentum 0.9 --weight_decay 5e-4 \
  --label_smoothing 0.1 --schedule cosine --warmup_epochs 3 --early_stop 0 --num_workers 4 \
  --seed 777 --split_seed 5201314 --save_ckpt 1

echo "### ALL SEED RUNS DONE ###"
