# 程式碼修改清單（相對 NVIDIA DLI 原始教材模板）

NVIDIA DLI 課程 notebook（含原始模板）因屬付費教材、未納入本公開 repo；本檔僅記錄當時相對教材模板的修改內容。修改分三類：**(A) 環境相容性修正**（教材 API 與本機 PyTorch 版本的落差）、**(B) 課程練習作答**（教材預留的 FIXME 實作題）、**(C) 單元 7 評量的超參數調整與新增檔案**。

## A. 環境相容性修正

| 檔案 | 修改 | 原因 |
|------|------|------|
| 01_mnist、02_asl、03_asl_cnn、04a、07 | `model = torch.compile(model)` → `model = getattr(model, '_orig_mod', model)`（保留 `.to(device)`） | `torch.compile` 後端 triton 不支援 Windows，執行到第一次 forward 會拋 `TritonMissing`；改為不編譯直接訓練，功能等價 |
| 04b_asl_predictions | `torch.load('model.pth', map_location=device)` 加上 `weights_only=False` | PyTorch 2.6+ 將 `weights_only` 預設改為 `True`（安全性變更），載入 04a 儲存的完整模型物件會拋 `UnpicklingError`；該檔為自產可信檔案 |
| 00～06 各本結尾的 shutdown cell | 加上 `skip-execution` cell tag（程式碼未改動） | headless 批次執行（nbconvert）時 `do_shutdown` 會中斷 kernel；tag 僅使該格在批次時跳過，互動使用不受影響 |
| 01_mnist | 移除結尾一個空白殘留 code cell | 模板殘留，無程式碼無輸出 |

## B. 課程練習作答（教材預留的 FIXME）

| 檔案 | 位置 | 作答內容 |
|------|------|----------|
| 02_asl | 建模練習 | `nn.Sequential(Flatten, Linear(784,512), ReLU, Linear(512,512), ReLU, Linear(512, n_classes=24))` |
| 02_asl | `get_batch_accuracy` 3 個 FIXME | `output.argmax(dim=1)`、與 `y` 比對、除以 `N` |
| 03_asl_cnn | `MyDataset.__init__` 4 個 FIXME | `pop('label')`、`reshape(-1, IMG_CHS, IMG_WIDTH, IMG_HEIGHT)` |
| 03_asl_cnn | DataLoader 練習 | `train_loader` 補上 `shuffle=True`（valid 保持不洗牌） |
| 03_asl_cnn | train/validate 辨識練習 | 訓練版 `model.train()`＋梯度更新；驗證版 `model.eval()`＋`torch.no_grad()` |
| 04b | `predict_letter` 8 個 FIXME | 讀圖→前處理→`unsqueeze(0)`→`.to(device)`→推論→`argmax(dim=1)`→查 `alphabet` |
| 05a | `doggy_door` | `argmax(dim=1)` |
| 05b | `presidential_doggy_door` | `pred < 0` 判定為 Bo（BCEWithLogits 的負 logit 對應 label 0） |
| 07 | 9 處 FIXME | `VGG16_Weights.DEFAULT`、凍結 `False`、`N_CLASSES=6`、`CrossEntropyLoss`、增強組合（見 C）、`n=32`、train `shuffle=True`／valid `False`、解凍 `True` |

## C. 單元 7 評量：超參數調整（含失敗嘗試，完整脈絡見報告 8.1）

| 項目 | 模板預設 | 最終採用 | 理由 |
|------|----------|----------|------|
| 資料增強 | 留白（自行設計） | `RandomResizedCrop(scale 0.9–1.0)` + `RandomHorizontalFlip` + `RandomRotation(10)`，**不用 ColorJitter** | 新鮮/腐爛的判別特徵是顏色，擾動顏色會破壞訊號（含 ColorJitter 的版本實測 87.84%/90.58% 未過門檻） |
| 凍結階段 epochs | 10 | 15 | 讓分類頭更收斂再微調 |
| 微調 learning rate | 1e-4 | **1e-6** | 1e-4 實測破壞預訓練特徵（train acc 94.6%→84.7%）；比照 05b 的微調原則 |
| 微調 epochs | 1 | 4 | 小學習率下溫和收斂 |

**新增檔案**：`run_assessment.py`（隨 DLI notebook 一併未收錄於本公開 repo） — 原版評分腳本由 DLI 雲端平台提供、教材包未附；此為本機重現版（同 notebook 前處理、對 `data/fruits/valid` 全部 329 張計算準確率、對照 92% 門檻），詳見報告 8.2 誠實聲明。
