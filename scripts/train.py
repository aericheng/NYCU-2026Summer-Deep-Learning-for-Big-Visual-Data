# -*- coding: utf-8 -*-
"""
train.py

07_assessment.ipynb（六類水果新鮮/腐爛分類，VGG16 遷移學習）的獨立 CLI 訓練腳本。

與 notebook 等價的流程：
  1. 載入 ImageNet 預訓練 VGG16，凍結 features/avgpool/classifier[0:3]。
  2. 接上自訂分類頭 (Linear(4096,500) -> ReLU -> Linear(500,6))，凍結階段訓練 --epochs 輪。
  3. 解凍整個 VGG16 base，改用極小學習率 (--finetune-lr) 微調 --finetune-epochs 輪。
  4. 對 valid set 做最終評估，印出 accuracy 並判定是否達到 --pass-threshold (預設 0.92)。
  5. 存模型權重與本次執行的設定/結果摘要到 --output-dir。

設計上不依賴任何 Jupyter/IPython API，純 argparse + stdlib，可在無 Jupyter 的背景程序中執行。
"""
import argparse
import glob
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# Windows 下 stdout/stderr 若非連接真實 console（例如被 pipe 或重導向到 log 檔），
# 會 fallback 成系統 ANSI codepage（繁中 Windows 常是 cp950），導致中文訊息變亂碼。
# 強制改成 UTF-8，確保背景執行寫入的 log 檔中文字元正確。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn as nn
import torchvision.io as tv_io
import torchvision.transforms.v2 as transforms
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision.models import VGG16_Weights, vgg16

DATA_LABELS = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges",
]
N_CLASSES = len(DATA_LABELS)
IMG_WIDTH, IMG_HEIGHT = 224, 224


def log(msg: str) -> None:
    """帶時間戳記的印出，並立即 flush（背景執行時確保 log 檔即時可見）。"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"--device 指定 {device_arg} 但 torch.cuda.is_available() 為 False，"
            "請確認 CUDA 版 torch 已安裝且驅動正常。"
        )
    return dev


class FruitsDataset(Dataset):
    """對應 notebook 的 MyDataset：把整個子集的圖片預先讀入並套用 pre_trans，搬到 device。"""

    def __init__(self, data_dir: str, pre_trans, device: torch.device):
        self.imgs = []
        self.labels = []
        data_dir = data_dir.rstrip("/\\") + "/"
        for l_idx, label in enumerate(DATA_LABELS):
            paths = sorted(glob.glob(data_dir + label + "/*.png"))
            if not paths:
                log(f"警告：{data_dir}{label}/ 底下找不到任何 .png 檔")
            for path in paths:
                img = tv_io.read_image(path, tv_io.ImageReadMode.RGB)
                self.imgs.append(pre_trans(img).to(device))
                self.labels.append(torch.tensor(l_idx).to(device))

    def __getitem__(self, idx):
        return self.imgs[idx], self.labels[idx]

    def __len__(self):
        return len(self.imgs)


def build_model(device: torch.device) -> nn.Sequential:
    """建立與 notebook cell-17 相同結構的模型：VGG16 特徵萃取 + 500 單元分類頭。"""
    weights = VGG16_Weights.DEFAULT
    vgg_model = vgg16(weights=weights)
    vgg_model.requires_grad_(False)  # 先凍結 base model

    model = nn.Sequential(
        vgg_model.features,
        vgg_model.avgpool,
        nn.Flatten(),
        vgg_model.classifier[0:3],
        nn.Linear(4096, 500),
        nn.ReLU(),
        nn.Linear(500, N_CLASSES),
    )
    return model.to(device), vgg_model


def get_batch_accuracy(output, y, n):
    pred = output.argmax(dim=1, keepdim=True)
    correct = pred.eq(y.view_as(pred)).sum().item()
    return correct / n


def run_train_epoch(model, loader, n, random_trans, optimizer, loss_fn):
    total_loss, total_acc = 0.0, 0.0
    model.train()
    for x, y in loader:
        output = model(random_trans(x))
        optimizer.zero_grad()
        batch_loss = loss_fn(output, y)
        batch_loss.backward()
        optimizer.step()
        total_loss += batch_loss.item()
        total_acc += get_batch_accuracy(output, y, n)
    return total_loss, total_acc


def run_valid_epoch(model, loader, n, loss_fn):
    total_loss, total_acc = 0.0, 0.0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            output = model(x)
            total_loss += loss_fn(output, y).item()
            total_acc += get_batch_accuracy(output, y, n)
    return total_loss, total_acc


def train_phase(
    phase_name,
    model,
    train_loader,
    train_n,
    valid_loader,
    valid_n,
    random_trans,
    optimizer,
    loss_fn,
    epochs,
):
    history = []
    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = run_train_epoch(
            model, train_loader, train_n, random_trans, optimizer, loss_fn
        )
        valid_loss, valid_acc = run_valid_epoch(model, valid_loader, valid_n, loss_fn)
        dt = time.time() - t0
        log(
            f"[{phase_name}] Epoch {epoch}/{epochs - 1} "
            f"- Train Loss: {train_loss:.4f} Train Acc: {train_acc:.4f} "
            f"- Valid Loss: {valid_loss:.4f} Valid Acc: {valid_acc:.4f} "
            f"- {dt:.1f}s"
        )
        history.append(
            {
                "phase": phase_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "valid_loss": valid_loss,
                "valid_acc": valid_acc,
                "seconds": dt,
            }
        )
    return history


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "07_assessment.ipynb 的獨立訓練腳本：VGG16 遷移學習做六類水果"
            "（新鮮/腐爛 x 蘋果/香蕉/柳橙）分類。"
        )
    )
    p.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="資料集根目錄，底下需有 train/ 與 valid/ 兩個子目錄，"
        "各自再有 6 個類別子資料夾 (freshapples, freshbanana, ...)。",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="scripts/output",
        help="模型權重與執行摘要的輸出目錄（不存在會自動建立）。預設 scripts/output。",
    )
    p.add_argument("--epochs", type=int, default=15, help="凍結 base model 階段的訓練輪數。預設 15。")
    p.add_argument(
        "--finetune-epochs",
        type=int,
        default=4,
        help="解凍 base model 後的微調輪數。設為 0 可跳過微調階段。預設 4。",
    )
    p.add_argument("--batch-size", type=int, default=32, help="DataLoader batch size。預設 32。")
    p.add_argument("--lr", type=float, default=1e-3, help="凍結階段 Adam 學習率。預設 1e-3（等同 notebook 的 Adam 預設值）。")
    p.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-6,
        help="微調階段 Adam 學習率，需遠小於 --lr 以免破壞預訓練特徵。預設 1e-6。",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto'（預設，偵測到 CUDA 就用 cuda 否則 cpu）、'cuda'、'cuda:0'、或 'cpu'。",
    )
    p.add_argument("--seed", type=int, default=42, help="隨機種子，固定以利重現。預設 42。")
    p.add_argument(
        "--pass-threshold",
        type=float,
        default=0.92,
        help="評分門檻，valid accuracy 達到此值視為 PASSED。預設 0.92。",
    )
    p.add_argument(
        "--model-name",
        type=str,
        default="fruits_vgg16",
        help="輸出檔名前綴。預設 fruits_vgg16。",
    )
    return p.parse_args()


def main():
    args = parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    log(f"執行參數: {vars(args)}")
    log(f"使用裝置: {device}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        log(f"GPU 名稱: {torch.cuda.get_device_name(idx)}")
        log(f"GPU capability: {torch.cuda.get_device_capability(idx)}")
    log(f"torch 版本: {torch.__version__}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights = VGG16_Weights.DEFAULT
    pre_trans = weights.transforms()
    random_trans = transforms.Compose(
        [
            transforms.RandomResizedCrop((IMG_WIDTH, IMG_HEIGHT), scale=(0.9, 1.0), ratio=(1.0, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ]
    )

    data_dir = args.data_dir.rstrip("/\\")
    train_path = data_dir + "/train/"
    valid_path = data_dir + "/valid/"

    log(f"載入訓練集: {train_path}")
    train_data = FruitsDataset(train_path, pre_trans, device)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    train_n = len(train_data)

    log(f"載入驗證集: {valid_path}")
    valid_data = FruitsDataset(valid_path, pre_trans, device)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False)
    valid_n = len(valid_data)

    log(f"訓練樣本數: {train_n}, 驗證樣本數: {valid_n}")
    if train_n == 0 or valid_n == 0:
        log("錯誤：訓練集或驗證集樣本數為 0，請確認 --data-dir 路徑正確。")
        sys.exit(1)

    model, vgg_base = build_model(device)
    loss_fn = nn.CrossEntropyLoss()

    all_history = []

    # 階段一：凍結 base model 訓練分類頭
    optimizer = Adam(model.parameters(), lr=args.lr)
    log(f"===== 階段一：凍結 base model，訓練 {args.epochs} 輪 (lr={args.lr}) =====")
    all_history += train_phase(
        "frozen", model, train_loader, train_n, valid_loader, valid_n,
        random_trans, optimizer, loss_fn, args.epochs,
    )

    # 階段二：解凍 base model 做微調
    if args.finetune_epochs > 0:
        vgg_base.requires_grad_(True)
        optimizer = Adam(model.parameters(), lr=args.finetune_lr)
        log(
            f"===== 階段二：解凍 base model 微調，訓練 {args.finetune_epochs} 輪 "
            f"(lr={args.finetune_lr}) ====="
        )
        all_history += train_phase(
            "finetune", model, train_loader, train_n, valid_loader, valid_n,
            random_trans, optimizer, loss_fn, args.finetune_epochs,
        )
    else:
        log("--finetune-epochs=0，跳過微調階段。")

    # 最終評估
    final_loss, final_acc = run_valid_epoch(model, valid_loader, valid_n, loss_fn)
    log(f"===== 最終評估 =====")
    log(f"Final Valid Loss: {final_loss:.4f}")
    log(f"Final Valid Accuracy: {final_acc:.4f}")
    passed = final_acc >= args.pass_threshold
    if passed:
        log(f"通過門檻 {args.pass_threshold:.0%} — PASSED")
    else:
        log(f"未達門檻 {args.pass_threshold:.0%} — NOT PASSED")

    # 存模型與摘要
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = output_dir / f"{args.model_name}_{timestamp}.pth"
    torch.save(model.state_dict(), model_path)
    log(f"模型權重已存到: {model_path}")

    summary = {
        "timestamp": timestamp,
        "args": vars(args),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device.index or 0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "train_n": train_n,
        "valid_n": valid_n,
        "final_valid_loss": final_loss,
        "final_valid_accuracy": final_acc,
        "pass_threshold": args.pass_threshold,
        "passed": passed,
        "history": all_history,
        "model_path": str(model_path),
    }
    summary_path = output_dir / f"{args.model_name}_{timestamp}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"執行摘要已存到: {summary_path}")

    log("訓練完成。")


if __name__ == "__main__":
    main()
