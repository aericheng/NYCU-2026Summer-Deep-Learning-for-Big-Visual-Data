# NVIDIA DLI 深度學習基礎理論與實踐 — HW1

學號：[REDACTED] ｜ 本地 GPU（RTX 5070 Ti）實作繳交 ｜ 07 綜合評量 **PASSED**

本繳交包含兩部分：

1. **八個單元的 notebook 實作**（2026-07-24 完成）— 見下表
2. **講義第 8 節「GPU 環境綜合實作作業」**（2026-08-07 補做）— 見 **[`gpu-env-assignment/`](gpu-env-assignment/)**，涵蓋 Colab 虛擬機／自己的 GPU／遠端 GPU（SSH + Tunnel）／Notebook 轉腳本背景執行四種模式的實作與比較。該資料夾的 [README](gpu-env-assignment/README.md) 有對照講義繳交清單的逐項索引，[分析報告](gpu-env-assignment/分析報告.md) 為四種模式的比較分析。三環境 benchmark：本機 RTX 5070 Ti fp32 33.35 TFLOPS、Colab T4 4.00、課程伺服器 T4 4.12。

## 第一部分：八單元 notebook 實作

| 內容 | 位置 |
|------|------|
| 報告（圖文版） | [實作報告.md](實作報告.md) ／ PDF 版：[實作報告.pdf](實作報告.pdf) |
| 程式（含執行輸出的 notebooks） | `notebooks/`（另含 `utils.py`、`run_assessment.py` 本機評分版） |
| **程式碼修改清單** | [CHANGES.md](CHANGES.md)；原始未修改模板在 `notebooks/originals/` 可直接 diff |
| 環境設定 | `env/`（pip freeze、PyTorch/CUDA 驗證、nvidia-smi） |
| 執行 log 檔 | `logs/`（各單元逐 cell 完整輸出） |
| 圖表與成果圖 | `images/`（學習曲線圖由 `logs/` 數據繪製） |
