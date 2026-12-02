# Đối sánh Trực diện 1-đối-1: `★ Fusion Gated Calibrated` (3 Nhánh) vs. `SPAI` (CVPR 2025 Pretrained)

- **Hệ thống đề xuất:** `★ fusion_gated_calibrated` (`checkpoints_2/`, 3 nhánh `Spatial + CLIP + Spectral 4-ch Radial` + Adaptive Gated Fusion + Dual-Mode Calibration $\tau^*=-5.2863, T^*=2.5364$).
- **Đối thủ SOTA tiền huấn luyện:** `SPAI` (`spai.pth`, Karageorgiou et al., CVPR 2025 — *Any-Resolution Masked Spectral Learning & Spectral Reconstruction Similarity*).
- **Giao thức công bằng:** Đánh giá đồng nhất trên cùng tập Test Defactify (`N = 43,800` ảnh = `7,300` ảnh/nguồn × `6` nguồn), cùng bộ nén JPEG in-memory và cùng hàm đo `metrics.py`.

## 1. Bảng Tổng hợp Toàn diện (Clean Test & Độ bền nén JPEG)

| Kịch bản | Mô hình | All-5 AUC | Known AUC | Unseen AUC | Known Bal-ACC | Unseen Bal-ACC | Unseen Recall | Real FPR | SD 3 AUC / Rec | MJ V6 AUC / Rec | DALL-E 3 AUC / Rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Test** | **★ Fusion Gated Calibrated** | `0.9929` | `0.9960` | `0.9882` | `96.81%` | `92.75%` | `87.58%` | `2.08%` | `0.9886` / `88.81%` | `0.9878` / `86.34%` | `0.9970` / `97.55%` |
| Clean Test | SPAI (CVPR 2025 Pretrained) | `0.8193` | `0.7879` | `0.8663` | `73.58%` | `76.66%` | `66.06%` | `12.74%` | `0.8974` / `73.70%` | `0.8351` / `58.42%` | `0.5192` / `16.85%` |
| *Clean Test* | *Δ (Calibrated − SPAI)* | `+0.1736` | `+0.2081` | `+0.1219` | `+23.23%` | `+16.09%` | `+21.51%` | `-10.66%` | `+0.0911` / `+15.11%` | `+0.1528` / `+27.92%` | `+0.4779` / `+80.70%` |
| **JPEG Q=70** | **★ Fusion Gated Calibrated** | `0.9936` | `0.9965` | `0.9893` | `96.40%` | `90.78%` | `82.55%` | `0.99%` | `0.9897` / `85.56%` | `0.9888` / `79.55%` | `0.9966` / `95.36%` |
| JPEG Q=70 | SPAI (CVPR 2025 Pretrained) | `0.8165` | `0.7737` | `0.8807` | `71.33%` | `75.01%` | `58.82%` | `8.79%` | `0.8941` / `61.77%` | `0.8673` / `55.88%` | `0.4825` / `9.84%` |
| *JPEG Q=70* | *Δ (Calibrated − SPAI)* | `+0.1771` | `+0.2228` | `+0.1086` | `+25.07%` | `+15.77%` | `+23.73%` | `-7.81%` | `+0.0956` / `+23.79%` | `+0.1215` / `+23.67%` | `+0.5141` / `+85.52%` |
| **JPEG Q=50** | **★ Fusion Gated Calibrated** | `0.9935` | `0.9969` | `0.9883` | `96.41%` | `88.94%` | `78.64%` | `0.75%` | `0.9919` / `84.85%` | `0.9847` / `72.42%` | `0.9966` / `94.40%` |
| JPEG Q=50 | SPAI (CVPR 2025 Pretrained) | `0.7678` | `0.7302` | `0.8242` | `68.03%` | `70.66%` | `55.40%` | `14.08%` | `0.8414` / `58.44%` | `0.8070` / `52.37%` | `0.4552` / `13.19%` |
| *JPEG Q=50* | *Δ (Calibrated − SPAI)* | `+0.2257` | `+0.2667` | `+0.1642` | `+28.38%` | `+18.28%` | `+23.23%` | `-13.33%` | `+0.1505` / `+26.41%` | `+0.1778` / `+20.05%` | `+0.5414` / `+81.21%` |
