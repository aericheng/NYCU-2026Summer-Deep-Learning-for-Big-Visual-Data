"""Shared data/model/training utilities for the HW2 P1-(c) CIFAR-10 improvement experiments.

This mirrors the protocol used in ee443_hw2_p1.ipynb (Better_CNN cell) as closely as possible
for the baseline reproduction, and provides configurable pieces (augmentation, architecture,
optimizer/schedule) for the improvement ladder. Notebook itself is never modified.

DATA_ROOT points at the same CIFAR-10 copy already downloaded for the notebook, so no re-download.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision import datasets, transforms

DATA_ROOT = (
    r"C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業"
    r"\EE443_Spring_2026___Homework_2-20260723\HW2\data"
)

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_transforms(augment: bool, normalize: bool, random_erasing: bool = False):
    train_ops = []
    if augment:
        train_ops += [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
    train_ops += [transforms.ToTensor()]
    if normalize:
        train_ops += [transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    if random_erasing:
        train_ops += [transforms.RandomErasing(p=0.5, scale=(0.02, 0.2))]
    train_tf = transforms.Compose(train_ops)

    eval_ops = [transforms.ToTensor()]
    if normalize:
        eval_ops += [transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    eval_tf = transforms.Compose(eval_ops)
    return train_tf, eval_tf


def get_loaders(batch_size=256, augment=True, normalize=True, random_erasing=False,
                 valid_ratio=0.2, split_seed=5201314, num_workers=0, eval_batch_size=None):
    """Builds train/valid/test loaders.

    Train/valid split uses the SAME 80/20 random_split protocol as the notebook (applied to the
    50000-image official CIFAR-10 train set), but with an explicit generator seed so our own runs
    are reproducible (the notebook itself never fixed this, despite `config['seed']` existing).
    Train-time transform (aug+normalize) is applied to the training subset; a separate eval-time
    transform (normalize only, no aug) is applied to the validation subset, by constructing two
    dataset instances split with the same seed.
    """
    train_tf, eval_tf = get_transforms(augment, normalize, random_erasing)

    full_train_aug = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=train_tf)
    full_train_eval = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=eval_tf)
    test_set = datasets.CIFAR10(root=DATA_ROOT, train=False, download=False, transform=eval_tf)

    n_total = len(full_train_aug)
    n_valid = int(n_total * valid_ratio)
    n_train = n_total - n_valid

    gen = torch.Generator().manual_seed(split_seed)
    train_idx, valid_idx = random_split(range(n_total), [n_train, n_valid], generator=gen)
    train_idx = list(train_idx)
    valid_idx = list(valid_idx)

    train_subset = torch.utils.data.Subset(full_train_aug, train_idx)
    valid_subset = torch.utils.data.Subset(full_train_eval, valid_idx)

    eval_bs = eval_batch_size or batch_size
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_subset, batch_size=eval_bs, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=eval_bs, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
    )
    return train_loader, valid_loader, test_loader


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Better_CNN(nn.Module):
    """Exact copy of the notebook's TODO 1-c architecture (cell 33), for baseline reproduction."""

    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )
        self.features = nn.Sequential(
            block(3, 32),
            nn.Dropout(0.25),
            block(32, 64),
            nn.Dropout(0.25),
            block(64, 128),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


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


class ResNetCIFAR(nn.Module):
    """Standard CIFAR ResNet (3x3 stem, no initial maxpool/stride) — from-scratch, no pretraining."""

    def __init__(self, block, num_blocks, num_classes=10, width=64, dropout=0.0):
        super().__init__()
        self.in_planes = width

        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.layer1 = self._make_layer(block, width, num_blocks[0], 1)
        self.layer2 = self._make_layer(block, width * 2, num_blocks[1], 2)
        self.layer3 = self._make_layer(block, width * 4, num_blocks[2], 2)
        self.layer4 = self._make_layer(block, width * 8, num_blocks[3], 2)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear = nn.Linear(width * 8 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        return self.linear(out)


def ResNet18_CIFAR(num_classes=10, width=64, dropout=0.0):
    return ResNetCIFAR(BasicBlock, [2, 2, 2, 2], num_classes, width, dropout)


def build_model(name: str, **kwargs) -> nn.Module:
    name = name.lower()
    if name == 'better_cnn':
        return Better_CNN()
    if name == 'resnet18':
        return ResNet18_CIFAR(**kwargs)
    raise ValueError(f'unknown model {name}')


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    correct, total, loss_sum, n_batches = 0, 0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        if criterion is not None:
            loss_sum += criterion(out, y).item()
            n_batches += 1
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    acc = correct / total
    mean_loss = loss_sum / n_batches if n_batches else None
    return acc, mean_loss


def train_model(model, train_loader, valid_loader, device, *,
                 epochs, lr, momentum=0.9, weight_decay=5e-4,
                 label_smoothing=0.0, schedule='cosine', warmup_epochs=0,
                 optimizer_name='sgd', use_amp=True, early_stop=None,
                 save_path=None, log_fn=print, time_budget_sec=None):
    """Generic trainer with cosine/step LR, warmup, label smoothing, AMP, optional early stop.

    Returns history dict and elapsed seconds. If save_path given, saves best-valid-acc checkpoint.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                     weight_decay=weight_decay, nesterov=True)
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer_name)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        if schedule == 'cosine':
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history = {'train_loss': [], 'train_acc': [], 'valid_loss': [], 'valid_acc': [], 'lr': []}
    best_valid_acc = -1.0
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total
        valid_acc, valid_loss = evaluate(model, valid_loader, device, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['valid_loss'].append(valid_loss)
        history['valid_acc'].append(valid_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        elapsed = time.time() - t0
        log_fn(f'Epoch [{epoch+1}/{epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} '
               f'valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f} elapsed={elapsed:.1f}s')

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1
            if early_stop is not None and no_improve >= early_stop:
                log_fn(f'Early stopping at epoch {epoch+1} (no improve for {early_stop} epochs).')
                break

        if time_budget_sec is not None and elapsed > time_budget_sec:
            log_fn(f'Time budget {time_budget_sec}s exceeded at epoch {epoch+1}, stopping.')
            break

    total_elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, total_elapsed, best_valid_acc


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
