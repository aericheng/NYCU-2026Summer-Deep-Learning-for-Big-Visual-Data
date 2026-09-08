#!/usr/bin/env bash
# run_background.sh
#
# 用 nohup 在背景啟動 train.py，把 PID 寫進 train.pid、log 導到 logs/train_<timestamp>.log。
# 用途：課程「GPU 環境綜合實作作業」要求的背景執行與日誌管理。
#
# 用法：
#   bash run_background.sh [傳給 train.py 的額外參數...]
#
# 環境變數（可覆寫預設值）：
#   PYTHON_BIN   Python 執行檔路徑（預設指向本機驗證過支援 RTX 5070 Ti / sm_120 的 venv）
#   DATA_DIR     資料集根目錄（預設指向本機已找到的 DLI fruits 資料集）
#
# 範例：
#   bash run_background.sh --epochs 15 --finetune-epochs 4
#   PYTHON_BIN=/c/path/to/python.exe bash run_background.sh --epochs 5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-C:\Users\user\Desktop\dev\rihscn\.venv\Scripts\python.exe}"
DATA_DIR="${DATA_DIR:-C:\Users\user\Desktop\NYCU\視覺大數據的深度學習\課程作業\NVIDIA DLI 深度學習基礎理論與實踐-20260723\DeepLearning\data\fruits}"

mkdir -p "$SCRIPT_DIR/logs"
mkdir -p "$SCRIPT_DIR/output"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$SCRIPT_DIR/logs/train_${TIMESTAMP}.log"
PID_FILE="$SCRIPT_DIR/train.pid"

echo "啟動背景訓練..."
echo "  Python: $PYTHON_BIN"
echo "  Data dir: $DATA_DIR"
echo "  Log file: $LOG_FILE"
echo "  額外參數: $*"

nohup "$PYTHON_BIN" "$SCRIPT_DIR/train.py" \
    --data-dir "$DATA_DIR" \
    --output-dir "$SCRIPT_DIR/output" \
    "$@" \
    > "$LOG_FILE" 2>&1 &

BG_PID=$!
echo "$BG_PID" > "$PID_FILE"

echo ""
echo "已在背景啟動，PID=$BG_PID（已寫入 $PID_FILE）"
echo ""
echo "追蹤訓練進度："
echo "  tail -f \"$LOG_FILE\""
echo ""
echo "確認程序是否還在跑："
echo "  ps -p \$(cat \"$PID_FILE\")"
echo ""
echo "停止訓練："
echo "  kill \$(cat \"$PID_FILE\")"
