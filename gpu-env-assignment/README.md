# GPU 環境綜合實作作業 — 繳交索引

課程：視覺大數據的深度學習｜姓名：鄭名翔｜整理日期：2026-08-07

本資料夾對應課程「從 Google Colab 虛擬機到自己的 GPU」實作作業，四種執行方式的產出與證據索引如下。

## 評分項目對照

| 評分項目 | 佔比 | 產出檔案 | 狀態 |
|---------|------|---------|------|
| 環境與 GPU 驗證 | 20% | `../env/*.txt`、`env/local-benchmark.txt`、`env/remote-benchmark.txt` | ✅ |
| Notebook → Python 腳本 | 25% | `../scripts/train.py`（11 個 argparse 參數）、`../scripts/output/*.pth`、`../scripts/output/*_summary.json` | ✅ |
| 背景執行與日誌 | 20% | 本機 `../scripts/run_background.sh` + `logs/`＋遠端 `remote-evidence/bench_*.log` | ✅ |
| Colab 虛擬機實作 | 15% | `colab/colab_gpu_env_check.ipynb`（含執行輸出） | ✅ |
| 分析與報告 | 20% | `分析報告.md` | ✅ |
| 遠端 GPU（SSH + Tunnel） | 併入上述 | `remote_bench.py`、`remote_setup.sh`、`remote-evidence/ssh-tunnel-jupyterlab.jpg` | ✅ |

## 關鍵結果速查

**三環境效能對照**（同一段 4096² matmul × 50 次的 benchmark）

| 環境 | GPU | fp32 | fp16 |
|------|-----|------|------|
| Google Colab 免費版 | Tesla T4 (sm_75) | 4.00 TFLOPS | 24.63 TFLOPS |
| 本機工作站 | RTX 5070 Ti (sm_120) | **33.35 TFLOPS** | **96.50 TFLOPS** |
| 課程 GPU 伺服器 | Tesla T4 × 5 (sm_75) | 4.12 TFLOPS | 25.51 TFLOPS |

兩張同型號 T4（Colab 與課程伺服器）實測差距 3.0–3.6%，反證 benchmark 本身可信；本機 8.3 倍的領先是真實硬體世代差距。

**train.py 訓練結果**（六類水果分類，VGG16 遷移學習）

- 階段一（凍結 base，15 epochs，lr=1e-3）：valid accuracy 0.9666，每 epoch 約 1.8–2.1 秒
- 階段二（解凍 fine-tune，4 epochs，lr=1e-6）：**valid accuracy 0.9818**，每 epoch 約 5.0 秒
- 課程門檻 0.92 — **PASSED**
- 執行裝置：cuda / NVIDIA GeForce RTX 5070 Ti / torch 2.11.0+cu128

## 重跑方式

```bash
# 前景執行（可看即時輸出）
"C:/Users/user/Desktop/dev/rihscn/.venv/Scripts/python.exe" ../scripts/train.py --help
"C:/Users/user/Desktop/dev/rihscn/.venv/Scripts/python.exe" ../scripts/train.py --epochs 15 --finetune-epochs 4

# 背景執行（nohup + PID + 時間戳 log）
bash ../scripts/run_background.sh --epochs 15 --finetune-epochs 4
tail -f ../scripts/logs/train_<timestamp>.log

# 遠端伺服器（需先連課程 VPN）
scp remote_bench.py remote_setup.sh <username>@<gpu-server-ip>:~/
ssh <username>@<gpu-server-ip> "bash remote_setup.sh"
```

## 注意事項（環境地雷，詳見分析報告附錄）

1. 本機**必須**用 `dev/rihscn/.venv` 的 Python（torch 2.11.0+cu128，支援 sm_120）；全域 Python 的 torch 2.7.1+cu118 不支援 RTX 5070 Ti。
2. 安裝 torch 生態套件一律加 `--index-url https://download.pytorch.org/whl/cu128`，否則會被靜默換成 cpu 版。
3. `train.py` 已在開頭 `sys.stdout.reconfigure(encoding="utf-8")`，Windows 下中文輸出才不會變亂碼。
