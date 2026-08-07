# NVIDIA DLI 深度學習基礎理論與實踐 — HW1

學號：[REDACTED] ｜ 本地 GPU（RTX 5070 Ti）實作繳交 ｜ 07 綜合評量 **PASSED**

## 繳交說明

**本作業（八個單元的 notebook 實作）已於 2026-07-24 於期限內完成並推送，其內容自該日起未再更動。**

本 repo 另於 2026-08-07 新增 [`gpu-env-assignment/`](gpu-env-assignment/) 資料夾，為課後自主完成的延伸實作，說明如下：

- **內容**：《視覺大數據的深度學習 實作環境》講義第 8 節的綜合練習（該講義第 2 頁課程流程表列為「綜合練習，建議 30 分鐘」），涵蓋 Colab 虛擬機／自己的 GPU／遠端 GPU（SSH + Port Forwarding）／Notebook 轉腳本背景執行四種模式的實作與比較。
- **為何在 8/7 進行**：該練習的「遠端 GPU」項目需使用課程 GPU 伺服器，而伺服器帳號於 **2026-07-30** 才開通（助教開通通知信），在 7/24 當下無法進行。
- **與原繳交的關係**：全部為新增檔案，未修改八個單元的任何 notebook、log 或成果圖。唯二的既有檔案改動是本 README 與 `實作報告.md` 各增補一段索引，指向新資料夾（原報告開頭「未使用 Colab 或雲端平台」一句因此延伸實作已不成立，一併更新）。

三環境 benchmark 結果：本機 RTX 5070 Ti fp32 33.35 TFLOPS、Colab T4 4.00、課程伺服器 T4 4.12。詳見 [分析報告](gpu-env-assignment/分析報告.md)。

## 第一部分：八單元 notebook 實作（2026-07-24 期限內完成）

| 內容 | 位置 |
|------|------|
| 報告（圖文版） | [實作報告.md](實作報告.md) ／ PDF 版：[實作報告.pdf](實作報告.pdf) |
| 程式（含執行輸出的 notebooks） | `notebooks/`（另含 `utils.py`、`run_assessment.py` 本機評分版） |
| **程式碼修改清單** | [CHANGES.md](CHANGES.md)；原始未修改模板在 `notebooks/originals/` 可直接 diff |
| 環境設定 | `env/`（pip freeze、PyTorch/CUDA 驗證、nvidia-smi） |
| 執行 log 檔 | `logs/`（各單元逐 cell 完整輸出） |
| 圖表與成果圖 | `images/`（學習曲線圖由 `logs/` 數據繪製） |
