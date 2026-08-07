#!/usr/bin/env bash
# 課程 GPU 伺服器（Tesla T4 × 5）環境建置 + benchmark + 背景執行示範
#
# 伺服器現況（2026-08-07 實測）：
#   Ubuntu 22.04.5 / Python 3.10.12，但 **pip、ensurepip、venv、conda、tmux 全都沒有**，
#   且 sudo 需要互動輸入密碼 → 無法在自動化流程中 apt install。
#
# 因此本腳本走「完全不需要 sudo」的路線：
#   wget get-pip.py → python3 get-pip.py --user → pip install --user
# 套件裝在 ~/.local，不動系統目錄。
#
# 用法：bash remote_setup.sh
set -euo pipefail

PIP="$HOME/.local/bin/pip"
PY="python3"

echo "[1/4] 安裝 pip 到使用者目錄（不需 sudo）"
if [ ! -x "$PIP" ]; then
    cd "$HOME"
    wget -q https://bootstrap.pypa.io/get-pip.py -O get-pip.py
    $PY get-pip.py --user -q
fi
"$PIP" --version

echo "[2/4] 安裝 torch（T4 = sm_75，driver 535 對應 CUDA 12.1 輪子）"
# 注意：安裝 torch 生態套件一律指定 --index-url，否則會被換成 PyPI 的 cpu 版
"$PIP" install --user -q torch --index-url https://download.pytorch.org/whl/cu121

echo "[3/4] 環境驗證 + benchmark（與 Colab / 本機同一段程式碼）"
$PY "$HOME/remote_bench.py" 2>&1 | tee "$HOME/remote-benchmark.txt"

echo "[4/4] 背景執行示範（nohup + PID + 時間戳 log）"
mkdir -p "$HOME/logs"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$HOME/logs/bench_${TS}.log"
nohup $PY "$HOME/remote_bench.py" > "$LOG" 2>&1 &
echo $! > "$HOME/bench.pid"
echo "已背景啟動，PID=$(cat "$HOME/bench.pid")，log=$LOG"
echo "  追蹤：tail -f $LOG"
echo "  確認：ps -p \$(cat ~/bench.pid)"
echo "  停止：kill \$(cat ~/bench.pid)"
