"""Run one ladder-step experiment and append a JSON result line + text log.

Usage example:
  python run_experiment.py --tag rung0a_baseline_exact --model better_cnn \
      --augment 0 --normalize 0 --epochs 60 --lr 0.03 --momentum 0.7 \
      --weight_decay 0 --schedule none --early_stop 20 --num_workers 0 --seed 5201314
"""
import argparse
import json
import os
import time

import torch

import common as C

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSONL = os.path.join(OUT_DIR, 'results.jsonl')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--model', default='better_cnn', choices=['better_cnn', 'resnet18'])
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--model_dropout', type=float, default=0.0)
    p.add_argument('--augment', type=int, default=0)
    p.add_argument('--normalize', type=int, default=0)
    p.add_argument('--random_erasing', type=int, default=0)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.03)
    p.add_argument('--momentum', type=float, default=0.7)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--label_smoothing', type=float, default=0.0)
    p.add_argument('--schedule', default='none', choices=['none', 'cosine'])
    p.add_argument('--warmup_epochs', type=int, default=0)
    p.add_argument('--optimizer', default='sgd', choices=['sgd', 'adamw'])
    p.add_argument('--early_stop', type=int, default=0, help='0 = disabled')
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=5201314)
    p.add_argument('--split_seed', type=int, default=5201314)
    p.add_argument('--use_amp', type=int, default=1)
    p.add_argument('--time_budget_sec', type=int, default=0, help='0 = disabled')
    p.add_argument('--save_ckpt', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    C.set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    log_path = os.path.join(OUT_DIR, f'log_{args.tag}.txt')
    log_f = open(log_path, 'w', encoding='utf-8')

    def log_fn(msg):
        print(msg)
        log_f.write(msg + '\n')
        log_f.flush()

    log_fn(f'=== {args.tag} === args={vars(args)}')

    train_loader, valid_loader, test_loader = C.get_loaders(
        batch_size=args.batch_size, augment=bool(args.augment), normalize=bool(args.normalize),
        random_erasing=bool(args.random_erasing), split_seed=args.split_seed,
        num_workers=args.num_workers,
    )

    model = C.build_model(args.model, width=args.width, dropout=args.model_dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_fn(f'model={args.model} n_params={n_params}')

    save_path = None
    if args.save_ckpt:
        save_path = os.path.join(OUT_DIR, f'ckpt_{args.tag}_seed{args.seed}.pt')

    t0 = time.time()
    history, elapsed, best_valid_acc = C.train_model(
        model, train_loader, valid_loader, device,
        epochs=args.epochs, lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
        schedule=args.schedule, warmup_epochs=args.warmup_epochs,
        optimizer_name=args.optimizer, use_amp=bool(args.use_amp),
        early_stop=(args.early_stop or None), save_path=save_path,
        log_fn=log_fn, time_budget_sec=(args.time_budget_sec or None),
    )

    test_acc, test_loss = C.evaluate(model, test_loader, device)
    n_epochs_ran = len(history['train_acc'])
    per_epoch_sec = elapsed / n_epochs_ran if n_epochs_ran else None

    log_fn(f'RESULT tag={args.tag} test_acc={test_acc*100:.2f}% best_valid_acc={best_valid_acc*100:.2f}% '
           f'epochs_ran={n_epochs_ran}/{args.epochs} elapsed={elapsed:.1f}s per_epoch={per_epoch_sec:.2f}s')

    result = {
        'tag': args.tag,
        'args': vars(args),
        'n_params': n_params,
        'test_acc': test_acc,
        'best_valid_acc': best_valid_acc,
        'epochs_ran': n_epochs_ran,
        'elapsed_sec': elapsed,
        'per_epoch_sec': per_epoch_sec,
        'final_train_acc': history['train_acc'][-1] if history['train_acc'] else None,
    }
    with open(RESULTS_JSONL, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result) + '\n')

    log_f.close()


if __name__ == '__main__':
    main()
