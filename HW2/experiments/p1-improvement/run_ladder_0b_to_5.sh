#!/bin/bash
set -e
cd "C:/Users/user/AppData/Local/Temp/claude/C--Users-user-Desktop-NYCU-----------/78ce1339-e92f-498f-917a-c740c229eb60/scratchpad/hw2-p1-improve"

echo "### rung0b: baseline, 40ep fixed, no norm/aug (matched-budget anchor) ###"
python run_experiment.py --tag rung0b_baseline_40ep --model better_cnn \
  --augment 0 --normalize 0 --epochs 40 --lr 0.03 --momentum 0.7 \
  --weight_decay 0 --schedule none --early_stop 0 --num_workers 4 --seed 5201314 --split_seed 5201314

echo "### rung1: + normalization only ###"
python run_experiment.py --tag rung1_plus_norm --model better_cnn \
  --augment 0 --normalize 1 --epochs 40 --lr 0.03 --momentum 0.7 \
  --weight_decay 0 --schedule none --early_stop 0 --num_workers 4 --seed 5201314 --split_seed 5201314

echo "### rung2: + augmentation (crop+flip) ###"
python run_experiment.py --tag rung2_plus_aug --model better_cnn \
  --augment 1 --normalize 1 --epochs 40 --lr 0.03 --momentum 0.7 \
  --weight_decay 0 --schedule none --early_stop 0 --num_workers 4 --seed 5201314 --split_seed 5201314

echo "### rung3: + architecture (ResNet18-CIFAR), same simple SGD protocol ###"
python run_experiment.py --tag rung3_plus_resnet18 --model resnet18 \
  --augment 1 --normalize 1 --epochs 40 --lr 0.03 --momentum 0.7 \
  --weight_decay 0 --schedule none --early_stop 0 --num_workers 4 --seed 5201314 --split_seed 5201314

echo "### rung4: + cosine LR schedule + warmup + momentum/wd tune ###"
python run_experiment.py --tag rung4_plus_schedule --model resnet18 \
  --augment 1 --normalize 1 --epochs 40 --lr 0.1 --momentum 0.9 --weight_decay 5e-4 \
  --schedule cosine --warmup_epochs 3 --early_stop 0 --num_workers 4 --seed 5201314 --split_seed 5201314

echo "### rung5: + label smoothing ###"
python run_experiment.py --tag rung5_plus_labelsmooth --model resnet18 \
  --augment 1 --normalize 1 --epochs 40 --lr 0.1 --momentum 0.9 --weight_decay 5e-4 \
  --label_smoothing 0.1 --schedule cosine --warmup_epochs 3 --early_stop 0 --num_workers 4 \
  --seed 5201314 --split_seed 5201314

echo "### ALL LADDER RUNS DONE ###"
