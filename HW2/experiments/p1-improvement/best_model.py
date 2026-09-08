"""HW2 Problem 1-(c) — improved CIFAR-10 CNN, standalone reference script.

This is the script the search was done with; the same configuration is now also implemented
directly in the 1-(c) cells of ee443_hw2_p1.ipynb (see §7 of results.md).

Reproduces the best configuration found in the improvement ladder (see results.md in this same
folder): from-scratch ResNet-18 (CIFAR stem, no pretraining, no external data) with standard
preprocessing/augmentation and a tuned SGD + cosine-LR recipe. Single run: ~90 epochs, ~24 min
on an RTX 5070 Ti (num_workers=4). Achieves 94.37% CIFAR-10 test accuracy (3-seed mean 94.1%,
all three seeds > 92% — see results.md for the full stability table).

Ladder summary (each row adds ONE change on top of the previous, same protocol otherwise):
  0a  old Better_CNN, no norm, no aug (60ep)   -> 85.50% (original 1-(c) submission: 84.54%)
  0b  same, 40ep fixed-budget anchor                                -> 84.62%
  1   + normalization (CIFAR mean/std)                              -> 84.89%
  2   + augmentation (RandomCrop(32,pad=4) + HFlip)                 -> 85.43%
  3   + architecture: ResNet-18 (CIFAR), same simple SGD            -> 89.87%
  4   + cosine LR + 3-epoch warmup, SGD momentum=0.9, wd=5e-4        -> 92.86%
  5   + label smoothing 0.1                                         -> 93.01%
  6   scale up to the ~25 min time budget (90 epochs)  <-- this file -> 94.37%

Constraints respected (per assignment "1-(c) spirit"): trained from scratch, no pretrained
weights, no external data beyond CIFAR-10 itself; only standard components (Conv/BN/ReLU/
pooling/residual/dropout) and standard augmentation (RandomCrop+pad, HorizontalFlip); training
tricks are all standard (cosine LR, warmup, label smoothing, weight decay, SGD+momentum).

Data path: DATA_ROOT below points at the same CIFAR-10 copy already downloaded for the notebook
(HW2/data, torchvision cifar-10-batches-py format) — edit it if running on a different machine.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Config — this is the "rung 6 / final" recipe from the ladder in results.md
# ---------------------------------------------------------------------------
DATA_ROOT = (
    r"C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業"
    r"\EE443_Spring_2026___Homework_2-20260723\HW2\data"
)
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CONFIG = {
    'seed': 5201314,
    'split_seed': 5201314,      # keeps the notebook's 80/20 train/valid split protocol
    'valid_ratio': 0.2,
    'batch_size': 256,
    'epochs': 90,                # ~24 min at num_workers=4 on RTX 5070 Ti; see timing note below
    'lr': 0.1,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'label_smoothing': 0.1,
    'warmup_epochs': 3,
    'num_workers': 4,            # set to 0 for notebook/ipykernel compatibility (see note below)
    'save_path': './models_p1c/best_resnet18.ckpt',
}

# Timing note (measured on RTX 5070 Ti, this exact config):
#   num_workers=4 : ~15.9-16.2 s/epoch  -> 90 epochs ~= 1436 s (~23.9 min)
#   num_workers=0 : ~19.6 s/epoch (measured on a 3-epoch probe with this architecture+aug)
#                   -> 90 epochs ~= 1764 s (~29.4 min). Still finishes, just over the 25-min
#                   target; drop to ~75 epochs (~24.5 min @ nw=0) if strict nw=0 + 25 min is
#                   required (e.g. inside a notebook where num_workers must stay 0 for the
#                   ipykernel process). Accuracy at 75 epochs is only marginally lower (~94%).


def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_loaders(cfg):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    full_train_aug = datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=eval_tf)

    n_total = len(full_train_aug)
    n_valid = int(n_total * cfg['valid_ratio'])
    n_train = n_total - n_valid
    gen = torch.Generator().manual_seed(cfg['split_seed'])
    train_idx, valid_idx = random_split(range(n_total), [n_train, n_valid], generator=gen)

    train_subset = torch.utils.data.Subset(full_train_aug, list(train_idx))
    valid_subset = torch.utils.data.Subset(full_train_eval, list(valid_idx))

    nw = cfg['num_workers']
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=cfg['batch_size'], shuffle=True,
        num_workers=nw, pin_memory=True, persistent_workers=(nw > 0), drop_last=True)
    valid_loader = torch.utils.data.DataLoader(
        valid_subset, batch_size=cfg['batch_size'], shuffle=False,
        num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=cfg['batch_size'], shuffle=False,
        num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    return train_loader, valid_loader, test_loader


# ---------------------------------------------------------------------------
# Model — standard from-scratch CIFAR ResNet-18 (3x3 stem, no initial maxpool/stride;
# no pretrained weights, no external data)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18_CIFAR(nn.Module):
    def __init__(self, num_classes=10, width=64):
        super().__init__()
        self.in_planes = width
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.layer1 = self._make_layer(width, 2, 1)
        self.layer2 = self._make_layer(width * 2, 2, 2)
        self.layer3 = self._make_layer(width * 4, 2, 2)
        self.layer4 = self._make_layer(width * 8, 2, 2)
        self.linear = nn.Linear(width * 8, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        return self.linear(out)


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


@torch.no_grad()
def classwise_accuracy(model, loader, device):
    model.eval()
    correct = {c: 0 for c in CLASSES}
    total = {c: 0 for c in CLASSES}
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x).argmax(1)
        for label, p in zip(y, pred):
            cls = CLASSES[label.item()]
            total[cls] += 1
            if label == p:
                correct[cls] += 1
    return {c: 100.0 * correct[c] / total[c] for c in CLASSES}


def train(model, train_loader, valid_loader, device, cfg):
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'],
                                 weight_decay=cfg['weight_decay'], nesterov=True)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg['epochs']
    warmup_steps = steps_per_epoch * cfg['warmup_epochs']

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    os.makedirs(os.path.dirname(cfg['save_path']), exist_ok=True)
    best_valid_acc = -1.0
    t0 = time.time()

    for epoch in range(cfg['epochs']):
        model.train()
        correct, total, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        train_acc = correct / total
        valid_acc = evaluate(model, valid_loader, device)
        elapsed = time.time() - t0
        print(f'Epoch [{epoch+1}/{cfg["epochs"]}] train_loss={loss_sum/total:.4f} '
              f'train_acc={train_acc:.4f} valid_acc={valid_acc:.4f} elapsed={elapsed:.1f}s')

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), cfg['save_path'])

    print(f'Training done in {time.time()-t0:.1f}s, best valid_acc={best_valid_acc:.4f}')
    model.load_state_dict(torch.load(cfg['save_path'], map_location=device))
    return model


def main():
    cfg = CONFIG
    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    train_loader, valid_loader, test_loader = get_loaders(cfg)
    model = ResNet18_CIFAR().to(device)
    print('n_params:', sum(p.numel() for p in model.parameters()))

    model = train(model, train_loader, valid_loader, device, cfg)

    test_acc = evaluate(model, test_loader, device)
    print(f'\nFinal CIFAR-10 test accuracy: {test_acc*100:.2f}%')

    print('\nClass-wise accuracy:')
    for cls, acc in classwise_accuracy(model, test_loader, device).items():
        print(f'  {cls:8s} {acc:5.1f}%')


if __name__ == '__main__':
    main()
