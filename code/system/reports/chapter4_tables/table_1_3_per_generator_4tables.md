## Bảng 1.3 (Tách 4 Bảng con) — Phân rã Hiệu năng Theo 5 Bộ sinh (`Clean Test 43,800` ảnh)

> Mỗi ô bộ sinh hiển thị gọn 2 chỉ số cốt lõi **`ROC-AUC / Balanced ACC`** (cặp 1:1 với `7,300` ảnh thật `MS_COCO`). Toàn bộ chỉ số chi tiết (kể cả `AP`, `Fake ACC`, `Macro-F1`) được lưu trong `table_1_3_per_generator_full.csv`.

### Bảng 1.3a — Phân rã theo Bộ sinh: Nhánh `Spatial (EfficientNet-B0)`

| Phiên bản | Mô hình | Real ACC (`MS_COCO`) | `SD 2.1` *(Known)*<br>`AUC / Bal` | `SDXL` *(Known)*<br>`AUC / Bal` | `DALL-E 3` *(Known)*<br>`AUC / Bal` | **`SD 3` *(Unseen)***<br>`AUC / Bal` | **`MJ V6` *(Unseen)***<br>`AUC / Bal` | **Unseen Macro**<br>`AUC / Bal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage A (`checkpoints/`) | Spatial (EfficientNet-B0 Head) | `98.26%` | `0.9402` / `82.81%` | `0.9373` / `83.66%` | `0.9877` / `94.46%` | `0.9104` / `75.81%` | `0.9345` / `80.32%` | `0.9224` / `78.07%` |
| Stage A (`checkpoints/`) | Ablation: Spatial (MLP) | `97.68%` | `0.9487` / `84.65%` | `0.9440` / `85.04%` | `0.9881` / `94.36%` | `0.9169` / `78.45%` | `0.9493` / `81.41%` | `0.9331` / `79.93%` |
| Stage B+C (`checkpoints_2/`) | Spatial (EfficientNet-B0 Head) | `97.90%` | `0.9390` / `88.45%` | `0.9372` / `88.93%` | `0.9846` / `94.77%` | `0.8972` / `80.10%` | `0.8991` / `80.64%` | `0.8981` / `80.37%` |
| Stage B+C (`checkpoints_2/`) | Ablation: Spatial (MLP) | `96.71%` | `0.9618` / `89.87%` | `0.9615` / `90.01%` | `0.9857` / `94.74%` | `0.9332` / `83.33%` | `0.9469` / `83.59%` | `0.9401` / `83.46%` |

### Bảng 1.3b — Phân rã theo Bộ sinh: Nhánh `Semantic (CLIP ViT-B/16)`

| Phiên bản | Mô hình | Real ACC (`MS_COCO`) | `SD 2.1` *(Known)*<br>`AUC / Bal` | `SDXL` *(Known)*<br>`AUC / Bal` | `DALL-E 3` *(Known)*<br>`AUC / Bal` | **`SD 3` *(Unseen)***<br>`AUC / Bal` | **`MJ V6` *(Unseen)***<br>`AUC / Bal` | **Unseen Macro**<br>`AUC / Bal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dùng chung (A & B+C) | Semantic (CLIP ViT-B/16 Probe) | `97.90%` | `0.9784` / `87.79%` | `0.9941` / `95.71%` | `0.9986` / `98.16%` | `0.9793` / `89.40%` | `0.9666` / `85.75%` | `0.9729` / `87.58%` |
| Dùng chung (A & B+C) | Ablation: Semantic CLIP (MLP) | `98.81%` | `0.9944` / `93.98%` | `0.9983` / `97.91%` | `0.9992` / `98.74%` | `0.9935` / `94.03%` | `0.9173` / `75.02%` | `0.9554` / `84.52%` |

### Bảng 1.3c — Phân rã theo Bộ sinh: Nhánh `Spectral (FFT CNN)`

| Phiên bản | Mô hình | Real ACC (`MS_COCO`) | `SD 2.1` *(Known)*<br>`AUC / Bal` | `SDXL` *(Known)*<br>`AUC / Bal` | `DALL-E 3` *(Known)*<br>`AUC / Bal` | **`SD 3` *(Unseen)***<br>`AUC / Bal` | **`MJ V6` *(Unseen)***<br>`AUC / Bal` | **Unseen Macro**<br>`AUC / Bal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage A (1ch Raw) | Spectral (FFT CNN Head) | `86.74%` | `0.9244` / `84.23%` | `0.9280` / `84.95%` | `0.6731` / `62.29%` | `0.8287` / `71.59%` | `0.9385` / `87.55%` | `0.8836` / `79.57%` |
| Stage A (1ch Raw) | Ablation: Spectral FFT (MLP) | `86.58%` | `0.9254` / `84.47%` | `0.9307` / `85.38%` | `0.6728` / `62.34%` | `0.8315` / `71.95%` | `0.9400` / `87.24%` | `0.8858` / `79.60%` |
| Stage B+C (4ch+Hann+Radial) | Spectral (FFT CNN Head) | `93.05%` | `0.9141` / `78.54%` | `0.9285` / `80.90%` | `0.6952` / `66.28%` | `0.8411` / `68.66%` | `0.9435` / `81.90%` | `0.8923` / `75.28%` |
| Stage B+C (4ch+Hann+Radial) | Ablation: Spectral FFT (MLP) | `86.95%` | `0.9167` / `82.29%` | `0.9342` / `84.92%` | `0.6855` / `63.40%` | `0.8447` / `72.81%` | `0.9543` / `88.86%` | `0.8995` / `80.83%` |

### Bảng 1.3d — Phân rã theo Bộ sinh: Nhóm Mô hình `Fusion 3 nhánh` (`2048-D`)

| Phiên bản | Mô hình | Real ACC (`MS_COCO`) | `SD 2.1` *(Known)*<br>`AUC / Bal` | `SDXL` *(Known)*<br>`AUC / Bal` | `DALL-E 3` *(Known)*<br>`AUC / Bal` | **`SD 3` *(Unseen)***<br>`AUC / Bal` | **`MJ V6` *(Unseen)***<br>`AUC / Bal` | **Unseen Macro**<br>`AUC / Bal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage A (`checkpoints/`) | Fusion Baseline (p=0.0) | `98.62%` | `0.9882` / `89.68%` | `0.9915` / `90.73%` | `0.9929` / `94.59%` | `0.9710` / `83.34%` | `0.9834` / `85.00%` | `0.9772` / `84.17%` |
| Stage A (`checkpoints/`) | Fusion Dropout (p=0.15) | `99.08%` | `0.9873` / `88.09%` | `0.9909` / `89.51%` | `0.9953` / `95.12%` | `0.9771` / `82.08%` | `0.9818` / `83.10%` | `0.9794` / `82.59%` |
| Stage A (`checkpoints/`) | ★ Fusion Gated Safe (τ=0, T*) | `99.29%` | `0.9938` / `90.27%` | `0.9960` / `92.72%` | `0.9951` / `95.32%` | `0.9843` / `85.71%` | `0.9842` / `82.21%` | `0.9843` / `83.96%` |
| Stage A (`checkpoints/`) | ★ Fusion Gated Calibrated (τ*, T*) | `97.97%` | `0.9938` / `94.38%` | `0.9960` / `96.14%` | `0.9951` / `96.72%` | `0.9843` / `90.99%` | `0.9842` / `88.08%` | `0.9843` / `89.54%` |
| Stage B+C (`checkpoints_2/`) | Fusion Baseline (p=0.0) | `98.52%` | `0.9857` / `92.23%` | `0.9900` / `93.01%` | `0.9931` / `95.66%` | `0.9734` / `86.63%` | `0.9885` / `89.74%` | `0.9810` / `88.18%` |
| Stage B+C (`checkpoints_2/`) | Fusion Dropout (p=0.15) | `98.64%` | `0.9880` / `91.93%` | `0.9906` / `92.37%` | `0.9945` / `95.70%` | `0.9777` / `86.00%` | `0.9852` / `86.79%` | `0.9814` / `86.40%` |
| Stage B+C (`checkpoints_2/`) | ★ Fusion Gated Safe (τ=0, T*) | `99.26%` | `0.9947` / `94.41%` | `0.9963` / `95.29%` | `0.9970` / `97.10%` | `0.9886` / `90.54%` | `0.9878` / `87.84%` | `0.9882` / `89.19%` |
| Stage B+C (`checkpoints_2/`) | **★ Fusion Gated Calibrated (τ*, T*)** | `97.92%` | `0.9947` / `96.00%` | `0.9963` / `96.68%` | `0.9970` / `97.73%` | **`0.9886` / `93.36%`** | **`0.9878` / `92.13%`** | **`0.9882` / `92.75%`** |

