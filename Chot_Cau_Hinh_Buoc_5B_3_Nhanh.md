# Tài liệu Tổng hợp Hệ thống Phát hiện Ảnh AI Đa nhánh (Spatial – Semantic – Spectral)

> [!NOTE]
> Tài liệu này tổng hợp chuẩn hóa toàn bộ đề tài theo **3 phần độc lập, dễ tra cứu** phục vụ viết Báo cáo Khóa luận và Slide Bảo vệ:
> - **[PHẦN I — KIẾN TRÚC HỆ THỐNG & PHƯƠNG PHÁP HUẤN LUYỆN](#phần-i--kiến-trúc-hệ-thống--phương-pháp-huấn-luyện)**
> - **[PHẦN II — KẾT QUẢ THỰC NGHIỆM & ĐỐI CHIẾU HAI GIAI ĐOẠN](#phần-ii--kết-quả-thực-nghiệm--đối-chiếu-hai-giai-đoạn)**
> - **[PHẦN III — HẠN CHẾ THỰC TẾ & HƯỚNG PHÁT TRIỂN ĐỀ TÀI](#phần-iii--hạn-chế-thực-tế--hướng-phát-triển-đề-tài)**

---

# PHẦN I — KIẾN TRÚC HỆ THỐNG & PHƯƠNG PHÁP HUẤN LUYỆN

## 1.1. Sơ đồ Tổng quan Luồng Xử lý Đa nhánh

Hệ thống khai thác đồng thời **3 miền thông tin bổ trợ nhau** (Điểm ảnh cục bộ – Tần số phổ – Ngữ nghĩa toàn cục), huấn luyện qua **2 Stage tách biệt** để tối ưu trên GPU 4 GB VRAM (`RTX 3050 Laptop`, `bfloat16`):

```mermaid
flowchart LR
    IMG["Ảnh đầu vào RGB"] --> VN["view_native (224×224)<br/>Cắt nguyên pixel gốc, không resize"]
    IMG --> VG["view_global (224×224)<br/>Resize cạnh ngắn 224 + CenterCrop"]

    VN --> B1["Nhánh 1: Spatial<br/>EfficientNet-B0 (Fine-tune 2 pha)<br/>Vector: 1280 chiều"]
    VN --> FFT["Biến đổi Phổ 2D FFT<br/>(Khử DC + Log1p + Z-score)"]
    FFT --> B3["Nhánh 3: Spectral<br/>Residual Spectral CNN (Train từ đầu)<br/>Vector: 256 chiều"]
    VG --> B2["Nhánh 2: Semantic<br/>CLIP ViT-B/16 (Đóng băng 100%)<br/>Vector: 512 chiều (L2-Norm)"]

    B1 --> LN["LayerNorm & Cân bằng năng lượng<br/>riêng từng nhánh"]
    B3 --> LN
    B2 --> LN

    LN --> GATE["Mạng cổng thích nghi GateNet<br/>g_i(x) ∈ (0, 2) nhân từng nhánh"]
    GATE --> MLP["Thân FusionMLP<br/>2048 → 512 → 128 → 1"]
    MLP --> CAL["Hiệu chuẩn (T*, τ*)<br/>→ Xác suất P(AI)"]
```

---

## 1.2. Bộ dữ liệu & Cơ chế Cân bằng Động `BalancedGroupSampler`

### 1. Phân chia Bộ dữ liệu `Defactify` (`94,272` ảnh hợp lệ — Không rò rỉ `group_id`)
Mỗi nhóm chủ đề (`group_id`) gồm **1 ảnh chụp thật (`MS_COCO`)** và các ảnh AI sinh ra từ cùng câu mô tả (`caption`):

| Tập dữ liệu | Tổng số ảnh | Ảnh Thật (`MS_COCO`) | Ảnh AI **Known** (`SD 2.1`, `SDXL`, `DALL-E 3`) | Ảnh AI **Unseen** (`SD 3`, `Midjourney V6`) | Vai trò |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** *(lọc Known)* | `27,812` | `6,953` | `20,859` (`6,953` × 3 bộ) | `0` *(ẩn hoàn toàn)* | Huấn luyện trọng số |
| **Validation** *(lọc Known)* | `5,836` | `1,459` | `4,377` (`1,459` × 3 bộ) | `0` *(ẩn hoàn toàn)* | Chọn `best_epoch` & hiệu chuẩn $(T^*, \tau^*)$ |
| **Test** *(đủ 6 nguồn)* | `43,800` | `7,300` | `21,900` (`7,300` × 3 bộ) | `14,600` (`7,300` × 2 bộ) | Kiểm định độc lập cuối kỳ + nén JPEG |

### 2. Giải quyết lệch lớp `1 Real : 3 AI` lúc huấn luyện (`prepare_data/balance_sample.py`)
Nếu đưa thẳng `27,812` ảnh Train vào học, mô hình sẽ thiên lệch về lớp AI (`75%`). Bộ chọn mẫu **`BalancedGroupSampler`** giải quyết triệt để qua 3 bước mỗi Epoch:
1. **Ép tỷ lệ `1 Real : 1 AI` (`50% : 50%`) theo từng `group_id`:** Mỗi epoch lấy toàn bộ `6,953` ảnh Real ghép với đúng `6,953` ảnh AI cùng `group_id` $\rightarrow$ `13,906` ảnh/epoch.
2. **Xoay vòng hoán vị không hoàn lại theo chu kỳ 3 Epochs:** Mỗi `group_id` tự bốc một hoán vị ngẫu nhiên của `[DALL-E 3, SD 2.1, SDXL]`. Qua đúng 3 epochs liên tiếp, độ phủ kho ảnh AI đạt tuyệt đối **`33.33% → 66.67% → 100.00%`** (`20,859 / 20,859` ảnh AI, không bỏ sót tấm nào).
3. **Giữ cặp đối chứng `(Real, AI)` cùng chủ đề nằm sát nhau trong mọi Mini-Batch:** Đảo ngẫu nhiên vị trí chẵn/lẻ rồi cắt theo `batch_size = 32` $\rightarrow$ mọi batch đều cân bằng cứng **`16 Real : 16 AI`**, không cần `pos_weight` và giữ `BatchNorm` ổn định tuyệt đối.

---

## 1.3. Kiến trúc Chi tiết 3 Nhánh Đặc trưng Độc lập (Stage 1)

| Thông tin nhánh | Nhánh 1: Điểm ảnh (`Spatial`) | Nhánh 2: Ngữ nghĩa (`Semantic`) | Nhánh 3: Tần số phổ (`Spectral`) |
| :--- | :--- | :--- | :--- |
| **File mã nguồn** | `code/system/branch/EfficientNet.py` | `code/system/branch/CLIP.py` | `code/system/branch/FFT.py` |
| **Đầu vào ảnh** | `view_native` `(3, 224, 224)` cắt nguyên gốc, không resize | `view_global` `(3, 224, 224)` resize cạnh ngắn về `224` + CenterCrop | `view_native` `224×224` $\rightarrow$ Biến đổi phổ 2D FFT (`1 kênh` ở GĐ 1; `4 kênh` ở GĐ 2) |
| **Mô hình gốc** | `EfficientNet-B0` (ImageNet-1K V1, 9 stages, 16 khối MBConv+SE) | `OpenAI CLIP ViT-B/16` (Visual Encoder 12 tầng Transformer) | `Residual Spectral CNN` tự thiết kế (CoordConv + Stem `s=1` + 4 ResStages) |
| **Chiến lược train** | **Fine-tune 2 pha:**<br>• Pha A (1 ep): khóa backbone, `head_lr=1e-3`<br>• Pha B: mở toàn mạng, `bb_lr=1e-4, head_lr=1e-3` | **Đóng băng 100% Backbone (`86.19M`):**<br>Lưu Feature Cache `.pt`, chỉ học lớp tuyến tính `LinearProbeHead` | **Huấn luyện từ đầu 100%:**<br>Khởi tạo Kaiming + `Zero-Init Residual` (`bn2.weight=0`), `lr=1e-3` |
| **Chuẩn hóa** | Z-score chuẩn ImageNet | Z-score chuẩn CLIP + `L2-Norm` đầu ra | Khử DC (`remove_dc=True`) + $\log(1+\|F\|)$ + Instance Z-score từng ảnh |
| **Vector đầu ra** | **`1280` chiều** (`AdaptiveAvgPool2d`) | **`512` chiều** (`\|f\|_2 = 1.0`) | **`256` chiều** (`[GAP ‖ GMP]` $\rightarrow$ `Projection`) |
| **Đầu phân loại lẻ** | `Dropout(0.2) → Linear(1280 → 1)` | `Linear(512 → 1)` *(không Dropout)* | `Dropout(0.3) → Linear(256 → 1)` |
| **Tham số huấn luyện** | **`4,008,829`** *(Head: `1,281`)* | **`513`** *(Tổng nhánh: `86,193,153`)* | **`5,317,409`** *(GĐ 1)* / **`5,374,817`** *(GĐ 2)* |

**Ba điểm thiết kế chuyên biệt của Nhánh Spectral (`FFT.py`):**
1. **`CoordConv` (Ghép kênh tọa độ không gian tần số):** Bổ sung kênh tọa độ chuẩn hóa $[-1, 1]$ (`[x, y]` ở GĐ 1; `[x, y, r]` ở GĐ 2) để tích chập biết chính xác tín hiệu đang nằm ở vùng tâm tần số thấp hay vùng rìa tần số cao.
2. **`Stem Conv3×3 (stride = 1)`, không dùng `MaxPool`:** Giữ nguyên độ phân giải phổ `224×224` ngay tầng đầu để không làm nhòe các đỉnh gai tần số rộng chỉ `1–2 pixel` do bộ giải mã AI tạo ra.
3. **Gom đặc trưng kép `Dual Spectral Pooling (GAP ‖ GMP)`:** `GAP` (trung bình toàn cục) đo độ dốc suy giảm năng lượng nền $1/f^\alpha$, trong khi `GMP` (cực đại toàn cục) tóm gọn các xung gai tuần hoàn bất thường.

---

## 1.4. Kiến trúc Hợp nhất (Stage 2): `FusionMLP` & `Adaptive Gated Fusion`

Khi sang Stage 2 (`code/system/branch/Fusion_mlp.py`), cả 3 nhánh Stage 1 được **đóng băng hoàn toàn** ở chế độ `.eval()` và lưu sẵn đặc trưng ra ổ cứng (`feature_cache/*.pt`).

### 1. Mạng cơ sở `FusionMLP` (`1,118,977` tham số)
- **Chuẩn hóa `LayerNorm` độc lập cho từng nhánh:** Áp dụng riêng `LayerNorm(1280)`, `LayerNorm(512)`, `LayerNorm(256)` trước khi nối thành `2048` chiều (ngăn đặc trưng CLIP có biên độ nhỏ $\pm 0.04$ bị chìm nghỉm dưới `EfficientNet-B0`).
- **Thân mạng phân loại đa tầng phi tuyến:**
  $$\text{Linear}(2048 \to 512) \to \text{GELU} \to \text{Dropout}(0.3) \to \text{Linear}(512 \to 128) \to \text{GELU} \to \text{Dropout}(0.2) \to \text{Linear}(128 \to 1)$$

### 2. Mô hình Đề xuất Chính thức: `★ Adaptive Gated Fusion` (`1,250,308` tham số)
Giữ nguyên 100% thân phân loại `2048 → 512 → 128 → 1` của `FusionMLP`, nhưng bổ sung **4 cơ chế chống phụ thuộc nhánh điểm ảnh (`Spatial Dominance`)**:
1. **Cân bằng năng lượng theo số chiều không tham số:** Nhân mỗi nhánh sau `LayerNorm` với $\alpha_b = \sqrt{512 / d_b}$ (`Spatial` $\times 0.6325$, `Semantic` $\times 1.0000$, `Spectral` $\times 1.4142$) để 1280 chiều của Spatial có tổng năng lượng ngang bằng với 2 nhánh còn lại.
2. **Mạng cổng điều tiết thích ứng (`GateNet: Dropout(0.2) → Linear(2048→64) → GELU → Linear(64→3)`):** Tự động học 3 trọng số cổng $g_b(x) = 2\sigma(u_b(x)) \in (0, 2)$ nhân vào từng nhánh tùy theo đặc điểm của mỗi bức ảnh.
3. **Tắt ngẫu nhiên nhánh bất đối xứng (`Asymmetric Spatial Dropout`) & Hàm phạt phụ (`Auxiliary Non-Spatial Loss`):** Trong lúc train, tắt ngẫu nhiên nhánh Spatial với tần suất cao hơn (`0.25` ở GĐ 1; `0.35` ở GĐ 2) và cộng thêm hàm loss phụ khi xóa nhánh Spatial về `0`, ép mạng khai thác sâu cả `CLIP` và `FFT`.
4. **Hiệu chuẩn hậu nghiệm không rò rỉ dữ liệu Test (`Post-hoc Calibration` trên Validation Known):**
   - Ước lượng nhiệt độ **`Temperature Scaling` ($T^*$)** bằng `L-BFGS` trên tập Validation để làm mượt xác suất đầu ra.
   - Ước lượng ngưỡng dịch **`Logit Shift` ($\tau^*$)** tại phân vị 98% của `1,459` ảnh thật tập Validation để cố định tỷ lệ báo nhầm ảnh thật quanh mức an toàn `FPR ≈ 2.0%` (`z_cal = (z_raw - τ*) / T*`).

---

## 1.5. Ba Cải tiến Trọng tâm từ Giai đoạn 1 (`checkpoints/`) sang Giai đoạn 2 (`checkpoints_2/`)

Để khắc phục hiện tượng báo nhầm ảnh thật cao ở nhánh FFT 1 kênh và sụt giảm độ chính xác khi ảnh bị nén qua mạng xã hội, Giai đoạn 2 (`checkpoints_2/`) nâng cấp đồng bộ 3 hạng mục:

| Thành phần nâng cấp | Giai đoạn 1 (`checkpoints/`) | Giai đoạn 2 (`checkpoints_2/`) | Mục đích & Hiệu quả kỹ thuật |
| :--- | :--- | :--- | :--- |
| **1. Đầu vào & Kiến trúc Nhánh FFT** | • **1 kênh** độ sáng trắng đen (`Y' gốc`)<br>• Không dùng cửa sổ làm mượt biên<br>• `CoordConv [x, y]` + ResNet 2D (`5.32M` params) | • **4 kênh phổ:** `Y' gốc` + `Kênh chi tiết nét & hạt nhiễu (Y' − Ảnh mờ)` + `2 kênh màu Cb, Cr`<br>• Nhân cửa sổ **`2D Hann Window`**<br>• Thêm `CoordConv [x, y, r]` + nhánh **`Radial 1D Conv`** trên `64` vòng đồng tâm (`5.37M` params) | • Xóa sạch nhiễu vệt chữ thập ở mép cắt ảnh<br>• Tách riêng lớp nhiễu bề mặt và sai lệch phổ màu<br>• **Giảm một nửa lỗi báo nhầm ảnh thật của FFT (`13.26% → 6.95%`)** |
| **2. Huấn luyện Chống suy giảm chất lượng** | • Chỉ huấn luyện trên ảnh gốc `Clean` (lật ngang `p = 0.5`)<br>• Nhãn cứng `BCE` (`Label Smoothing = 0.0`) | • Mô phỏng nén **`JPEG`** (`p = 0.5, Q ∈ [50, 95]`) + **`Gaussian Blur`** (`p = 0.25`) + **`Resize Jitter`** (`p = 0.2`)<br>• Làm mềm nhãn **`Label Smoothing = 0.02`** | • Chống sụp đổ khi ảnh bị nén qua Facebook/Zalo<br>• Giảm hiện tượng học tủ vào vân pixel sạch của 3 bộ AI đã biết |
| **3. Điều tiết Cổng `Adaptive Gate Fusion`** | • Phạt ghim trọng số cổng cố định quanh mức `1.0`<br>• Tắt ngẫu nhiên nhánh điểm ảnh `25%` (`spatial_drop = 0.25`, `aux_loss = 0.1`) | • Tháo bỏ ghim `1.0`, mở tự do cổng trên mức sàn **`GateFloor = 0.35`** $\rightarrow g_i(x) \in (0.35, 2.0)$<br>• Tăng tắt nhánh điểm ảnh lên **`35%`** (`spatial_drop = 0.35`, `aux_loss = 0.2`) | • Cho phép cổng tự động hạ thấp nhánh điểm ảnh và khuếch đại `CLIP / FFT` khi gặp ảnh AI thế hệ mới hoặc ảnh nén |

---

## 1.6. Cấu trúc Thư mục Mã nguồn & Lưu trữ Trọng số

```text
DATN/
├── code/
│   ├── pre_processing/pre_processing_all_and_branchs/  # Tiền xử lý view_native, view_global & 2D FFT
│   └── system/
│       ├── prepare_data/       # split_dataset.py, balance_sample.py, dataset.py
│       ├── branch/             # base.py, EfficientNet.py, CLIP.py, FFT.py, Fusion_mlp.py
│       ├── train/              # metrics.py, engine.py, train_branch.py, extract_features.py, train_fusion.py
│       ├── checkpoints/        # Trọn bộ trọng số, feature_cache & evaluation của GIAI ĐOẠN 1
│       └── checkpoints_2/      # Trọn bộ trọng số, feature_cache & evaluation của GIAI ĐOẠN 2 (Chính thức)
├── figures/                    # Toàn bộ biểu đồ lịch sử huấn luyện, phổ 2D FFT & biểu đồ so sánh 2 giai đoạn
└── predict_single.ipynb        # Notebook kiểm thử suy luận thực tế trên từng bức ảnh lẻ
```

---

# PHẦN II — KẾT QUẢ THỰC NGHIỆM & ĐỐI CHIẾU HAI GIAI ĐOẠN

## 2.1. Quy ước Đánh giá Công bằng & Bộ Chỉ số Báo cáo
Trên tập Test (`43,800` ảnh = `7,300` ảnh Thật + `36,500` ảnh AI từ 5 bộ sinh), để không bị méo số liệu bởi tỷ lệ lệch `1 Real : 5 AI`, hệ thống đánh giá theo từng cặp cân bằng **`1 Real : 1 AI`** (`7,300 Real` đối đầu `7,300 AI` của từng nguồn) rồi lấy trung bình cộng:
- **`ROC-AUC`:** Khả năng xếp hạng phân tách ảnh AI cao hơn ảnh Thật trên mọi ngưỡng cắt (chỉ số chọn checkpoint chính).
- **`Bal-ACC` (Balanced Accuracy):** Độ chính xác cân bằng $50\%$ Real : $50\%$ AI tại ngưỡng quyết định ($\frac{\text{Recall} + 1 - \text{FPR}}{2}$).
- **`Test Recall` (Độ bao phủ ảnh AI):** Tỷ lệ $\%$ ảnh AI bị phát hiện đúng trên tổng số `36,500` ảnh AI.
- **`Real FPR` (Tỷ lệ báo nhầm ảnh thật):** Tỷ lệ $\%$ ảnh chụp thật `MS_COCO` bị hệ thống báo oan thành AI (*càng thấp càng an toàn*).

---

## 2.2. Kết quả Giai đoạn 1 (`checkpoints/` — Huấn luyện Ảnh Sạch & FFT 1 kênh)

Số liệu trích xuất từ `code/system/checkpoints/stage2/evaluation/clean_test.json`:

| Mô hình (`checkpoints/`) | Số chiều ($D$) | Val Known `AUC / Bal-ACC` | Test Known (3 nguồn AI đã biết) `AUC / Bal-ACC` | Test Unseen (`SD 3` & `MJ V6`) `AUC / Bal-ACC` | Độ bao phủ ảnh AI (`Test Recall`) *(Tổng — Known / Unseen)* | Báo nhầm ảnh thật (`Real FPR`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **EfficientNet-B0** *(Spatial)* | `1280` | `0.9985 / 98.22%` | `0.9551 / 86.98%` | `0.9224 / 78.07%` | `68.56%` *(`75.69% / 57.87%`)* | `1.74%` |
| **CLIP ViT-B/16** *(Semantic)* | `512` | `0.9960 / 97.02%` | `0.9904 / 93.89%` | `0.9729 / 87.58%` | `84.82%` *(`89.88% / 77.25%`)* | `2.10%` |
| **FFT CNN** *(Spectral 1 kênh)* | `256` | `0.9794 / 92.32%` | `0.8418 / 77.16%` | `0.8836 / 79.57%` | `69.51%` *(`67.58% / 72.40%`)* | `13.26%` |
| **EfficientNet-B0 + CLIP** | `1792` | `0.9995 / 99.10%` | `0.9870 / 90.74%` | `0.9690 / 83.23%` | `76.65%` *(`82.65% / 67.64%`)* | `1.18%` |
| **EfficientNet-B0 + FFT** | `1536` | `0.9991 / 98.52%` | `0.9771 / 88.06%` | `0.9547 / 79.53%` | `71.01%` *(`77.83% / 60.77%`)* | `1.71%` |
| **CLIP ViT-B/16 + FFT** | `768` | `0.9997 / 99.43%` | **`0.9957`** `/ 94.21%` | `0.9799 / 84.48%` | `81.39%` *(`89.17% / 69.72%`)* | **`0.75%`** |
| **Fusion MLP** *(3 nhánh tĩnh)* | `2048` | `0.9997 / 99.26%` | `0.9909 / 91.67%` | `0.9772 / 84.17%` | `78.72%` *(`84.72% / 69.73%`)* | `1.38%` |
| **★ Adaptive Gate Fusion** *($\tau^*, T^*$)* | `2048` | **`0.9998`** `/ 98.95%` | `0.9950 /` **`95.75%`** | **`0.9843 / 89.54%`** | **`88.55%`** *(`93.52% / 81.10%`)* | `2.03%` |

---

## 2.3. Kết quả Giai đoạn 2 (`checkpoints_2/` — Bản Cải tiến Chính thức)

Số liệu trích xuất từ `code/system/checkpoints_2/stage2/evaluation/clean_test.json`:

| Mô hình (`checkpoints_2/`) | Số chiều ($D$) | Val Known `AUC / Bal-ACC` | Test Known (3 nguồn AI đã biết) `AUC / Bal-ACC` | Test Unseen (`SD 3` & `MJ V6`) `AUC / Bal-ACC` | Độ bao phủ ảnh AI (`Test Recall`) *(Tổng — Known / Unseen)* | Báo nhầm ảnh thật (`Real FPR`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **EfficientNet-B0** *(+ JPEG/Blur Aug)* | `1280` | `0.9977 / 98.23%` | `0.9536 / 90.72%` | `0.8981 / 80.37%` | `75.25%` *(`83.53% / 62.83%`)* | `2.10%` |
| **CLIP ViT-B/16** *(Semantic cố định)* | `512` | `0.9960 / 97.02%` | `0.9904 / 93.89%` | `0.9729 / 87.58%` | `84.82%` *(`89.88% / 77.25%`)* | `2.10%` |
| **FFT CNN** *(4 kênh + Hann + Radial)* | `256` | `0.9722 / 90.14%` | `0.8459 / 75.24%` | `0.8923 / 75.28%` | `57.46%` *(`57.43% / 57.50%`)* | **`6.95%`** *(giảm 1/2)* |
| **EfficientNet-B0 + CLIP** | `1792` | `0.9995 / 98.93%` | `0.9859 / 93.70%` | `0.9608 / 86.99%` | `84.15%` *(`89.53% / 76.10%`)* | `2.12%` |
| **EfficientNet-B0 + FFT** | `1536` | `0.9992 / 98.63%` | `0.9772 / 91.53%` | `0.9587 / 83.27%` | `78.52%` *(`85.14% / 68.60%`)* | `2.07%` |
| **CLIP ViT-B/16 + FFT** | `768` | `0.9998 / 99.29%` | `0.9940 / 94.89%` | `0.9844 / 88.27%` | `85.74%` *(`91.04% / 77.79%`)* | **`1.26%`** |
| **Fusion MLP** *(3 nhánh tĩnh)* | `2048` | `0.9997 / 99.13%` | `0.9896 / 93.63%` | `0.9810 / 88.18%` | `84.38%` *(`88.74% / 77.85%`)* | `1.48%` |
| **★ Adaptive Gate Fusion** *($\tau^*, T^*$)* | `2048` | **`0.9999 / 99.53%`** | **`0.9960 / 96.81%`** | **`0.9882 / 92.75%`** | **`92.45%`** *(`95.69% / 87.58%`)* | `2.08%` |

*(Ghi chú: Cùng file `best_fusion_gated.pth` ở GĐ 2 nếu chạy ở chế độ ngưỡng khắt khe `Safe (τ = 0, T* = 2.54)` đạt tỷ lệ báo nhầm ảnh thật cực thấp `Real FPR = 0.74%` và `Overall Bal-ACC = 93.04%`; còn ở chế độ chuẩn `Calibrated (τ* = -5.29, T* = 2.54)` đạt đỉnh `Overall AUC = 0.9929` và `Overall Bal-ACC = 95.18%`).*

---

## 2.4. Đối chiếu Trực diện Giai đoạn 1 vs. Giai đoạn 2 & Độ bền Chống nén JPEG

### 1. Bảng Tóm tắt Các Hạng mục Tăng trưởng Đắt giá Nhất (`GĐ 1 → GĐ 2`)

| Hạng mục đánh giá trên Tập Test (`43,800` ảnh) | Giai đoạn 1 (`checkpoints`) | Giai đoạn 2 (`checkpoints_2`) | Mức cải thiện ($\Delta$) |
| :--- | :-: | :-: | :--- |
| **Tỷ lệ báo nhầm ảnh thật của riêng Nhánh FFT (`Real FPR`)** | `13.26%` *(968 ảnh)* | **`6.95%`** *(507 ảnh)* | **Giảm gần 1/2 lỗi báo oan (`-6.31%`)** |
| **Test Known `AUC / Bal-ACC` (`★ Adaptive Gate Fusion`)** | `0.9950 / 95.75%` | **`0.9960 / 96.81%`** | **Tăng `+1.06%` Bal-ACC** |
| **Test Unseen `AUC / Bal-ACC` (`★ Adaptive Gate Fusion`)** | `0.9843 / 89.54%` | **`0.9882 / 92.75%`** | **Tăng `+3.21%` Bal-ACC** |
| **Test Tổng hợp cả 5 bộ AI `AUC / Bal-ACC`** | `0.9907 / 93.26%` | **`0.9929 / 95.18%`** | **Tăng `+1.92%` Bal-ACC** |
| **Tổng Độ bao phủ 5 bộ AI (`Overall Test Recall`)** | `88.55%` *(32,322 ảnh)* | **`92.45%`** *(33,743 ảnh)* | **Tăng `+3.90%` *(bắt thêm `+1,421` ảnh AI)*** |
| **Độ bao phủ riêng AI thế hệ mới (`Unseen Recall`: `SD 3` & `MJ V6`)** | `81.10%` | **`87.58%`** | **Tăng `+6.48%`** |

### 2. Chi tiết trên Từng Bộ sinh AI của `★ Adaptive Gate Fusion` (`7,300` ảnh AI / nguồn)

| Nguồn sinh ảnh AI | Nhóm | `AUC` (`GĐ 1 → GĐ 2`) | `Bal-ACC` (`GĐ 1 → GĐ 2`) | Độ bao phủ `Recall` (`GĐ 1 → GĐ 2`) | Số ảnh AI bắt trúng (`TP / 7,300`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **`Stable Diffusion 2.1`** | Known | `0.9938 →` **`0.9947`** | `94.75% →` **`96.00%`** | `91.52% →` **`94.08%`** *(+2.56%)* | `6,681 →` **`6,868`** |
| **`Stable Diffusion XL`** | Known | `0.9960 →` **`0.9963`** | `96.21% →` **`96.68%`** | `94.45% →` **`95.45%`** *(+1.00%)* | `6,895 →` **`6,968`** |
| **`DALL-E 3`** | Known | `0.9951 →` **`0.9970`** | `96.28% →` **`97.73%`** | `94.59% →` **`97.55%`** *(+2.96%)* | `6,905 →` **`7,121`** |
| **`Stable Diffusion 3`** | **Unseen** | `0.9843 →` **`0.9886`** | `90.89% →` **`93.36%`** | `83.81% →` **`88.81%`** *(+5.00%)* | `6,118 →` **`6,483`** |
| **`Midjourney V6`** | **Unseen** | `0.9842 →` **`0.9878`** | `88.18% →` **`92.13%`** | `78.19% →` **`86.34%`** *(+8.15%)* | `5,708 →` **`6,303`** |

### 3. Độ bền Chống nén Ảnh `JPEG` qua 4 Mức Chất lượng (`Q = 90, 70, 50, 30`)
Đo bằng `Test Macro-All Balanced Accuracy` (kèm `Test Unseen Balanced Accuracy` trong ngoặc) từ `jpeg_robustness.json`:

| Mô hình | Ảnh gốc `Clean` | Nén nhẹ `Q90` | Nén vừa `Q70` | Nén mạnh `Q50` | Nén cực nặng `Q30` | Mức tăng tại `Q30` (`GĐ 1 → GĐ 2`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **EfficientNet-B0 (GĐ 1)** | `83.41%` *(78.07%)* | `84.25%` *(79.31%)* | `78.36%` *(72.20%)* | `73.91%` *(67.41%)* | `71.46%` *(64.86%)* | — |
| **EfficientNet-B0 (GĐ 2)** | **`86.58%`** *(80.37%)* | **`87.34%`** *(81.50%)* | **`84.53%`** *(77.85%)* | **`85.79%`** *(78.82%)* | **`84.33%`** *(75.75%)* | **Tăng vọt `+12.87%`** |
| **Fusion MLP (GĐ 1)** | `88.67%` *(84.17%)* | `89.45%` *(85.23%)* | `83.76%` *(78.17%)* | `79.14%` *(72.53%)* | `76.57%` *(70.88%)* | — |
| **Fusion MLP (GĐ 2)** | **`91.45%`** *(88.18%)* | **`92.41%`** *(89.55%)* | **`89.25%`** *(84.98%)* | **`89.66%`** *(84.76%)* | **`88.90%`** *(82.55%)* | **Tăng vọt `+12.33%`** |
| **★ Adaptive Gate (GĐ 1)** | `93.26%` *(89.54%)* | `93.82%` *(90.51%)* | `90.30%` *(85.38%)* | `85.95%` *(79.77%)* | `84.42%` *(78.68%)* | — |
| **★ Adaptive Gate (GĐ 2)** | **`95.18%`** *(92.75%)* | **`95.71%`** *(93.83%)* | **`94.15%`** *(90.78%)* | **`93.42%`** *(88.94%)* | **`92.58%`** *(87.48%)* | **Tăng vọt `+8.16%`** *(Unseen `+8.80%`)* |

> **Tệp biểu đồ trực quan phục vụ chèn Slide:**
> - So sánh tổng hợp 2 giai đoạn: `figures/comparison/compare_ck1_vs_ck2_dashboard.png` và `figures/comparison/compare_ck1_vs_ck2_key_gains.png`.
> - Phân tích dấu vân tay phổ 2D FFT 4 kênh có cửa sổ Hann: `figures/fft/fft_all6_radial_deviation_checkpoint_2.png` và `figures/fft/fft_2d_hann_5ai_fingerprints_checkpoint_2.png`.
> - Lịch sử huấn luyện từng nhánh: `figures/{efficientnet,fft,clip}/*_dashboard_checkpoint_2.png`.

---

# PHẦN III — HẠN CHẾ THỰC TẾ & HƯỚNG PHÁT TRIỂN ĐỀ TÀI

## 3.1. Ba Hạn chế Thực tế Đã Nhận diện Qua Kiểm thử

Bên cạnh hiệu năng cao trên tập kiểm định chuẩn (`95.18%` Balanced Accuracy, `0.9929` AUC), quá trình kiểm thử thực tế trên ảnh ngoài đời (`predict_single.ipynb`) chỉ ra **3 giới hạn khách quan** của hệ thống hiện tại:

1. **Lệch miền cảm biến giữa kho ảnh `MS_COCO` và Camera điện thoại hiện đại (*Sensor / ISP Domain Shift*):**
   - Toàn bộ ảnh thật trong tập huấn luyện `Defactify` đến từ `MS_COCO` (chụp bằng máy ảnh DSLR/máy ảnh số thập niên 2010–2014, giữ nguyên nhiễu hạt cảm biến tự nhiên).
   - Trong khi đó, ảnh selfie chụp bằng điện thoại đời mới (iPhone/Samsung bật *Smart HDR*, khử nhiễu đa khung hình và làm mịn da tự động) rồi gửi nén lại nhiều tầng qua Zalo/WhatsApp bị mất nhiễu hạt tự nhiên và xuất hiện lưới nén khối $8 \times 8$, dễ làm nhánh `CLIP` và `FFT` nghi ngờ là ảnh AI.
2. **Điểm mù của chiến lược cắt 1 ô tâm cố định (`Center-Crop 224×224 Blind Spot`):**
   - Để giữ nguyên pixel gốc không resize, nhánh `Spatial` và `Spectral` hiện chỉ lấy **1 vùng cắt `224×224` ở chính giữa bức ảnh**.
   - Nếu tâm của một bức ảnh độ phân giải cao (`1024×1024` hoặc poster đồ họa) vô tình rơi trúng mảng tường trắng, bầu trời đồng màu hoặc nền chữ phẳng, hai nhánh cục bộ này sẽ thiếu chi tiết kết cấu để phân tích (phải dựa hoàn toàn vào nhánh `CLIP` nhìn toàn cảnh).
3. **Giới hạn trước bài toán Chỉnh sửa Cục bộ (*AI Inpainting / Local Tampering*):**
   - Hệ thống hiện tại đưa ra **1 nhãn phân loại cho toàn bức ảnh** (*Ảnh Thật* hoặc *Ảnh AI*), chưa khoanh vùng được trường hợp một bức ảnh chụp thật nhưng chỉ bị AI ghép mặt (*Deepfake*) hoặc xóa/vẽ đè một vật thể nhỏ ở góc ảnh (*Generative Fill*).

---

## 3.2. Lộ trình Hướng phát triển Tiếp theo của Đề tài

Từ các hạn chế thực nghiệm trên, đề tài đề xuất **5 hướng phát triển cụ thể** cho giai đoạn tiếp theo:

| STT | Hướng phát triển | Giải pháp kỹ thuật đề xuất | Giá trị mang lại |
| :-: | :--- | :--- | :--- |
| **1** | **Chọn lọc Đa vùng Giàu kết cấu ngay từ lúc Huấn luyện (*Texture-Aware Multi-Patch*)** | Thay vì chỉ cắt 1 ô tâm `224×224`, chia ảnh gốc thành lưới các ô nhỏ, chấm điểm độ biến thiên pixel để chọn ra **Top-$K$ ô giàu chi tiết nhất và nghèo chi tiết nhất** (theo hướng *PatchCraft*) đưa vào huấn luyện đồng bộ từ Stage 1. | Xóa bỏ hoàn toàn "điểm mù cắt tâm" trên ảnh poster, ảnh góc rộng có nền trời/tường phẳng ở giữa. |
| **2** | **Mở rộng Tập ảnh Thật Đời mới & Đa nền tảng Mạng xã hội** | Bổ sung vào tập huấn luyện nguồn ảnh chụp thật từ **Smartphone hiện đại (iOS/Android có xử lý HDR/chân dung)** và chuỗi hậu xử lý thực tế (chụp màn hình, nén kép qua Zalo, Messenger, Facebook, TikTok). | Khắc phục triệt để hiện tượng báo nhầm ảnh selfie điện thoại bị làm mịn da tự động (*ISP Domain Shift*). |
| **3** | **Khai thác Đa tầng Đặc trưng Trung gian của Vision Transformer** | Thay vì chỉ lấy vector `512` chiều ở tầng cuối cùng của `CLIP ViT-B/16`, trích xuất và hợp nhất có trọng số các tầng Transformer trung gian (tầng 4, 8, 12) kết hợp tinh chỉnh nhẹ qua **LoRA / Orthogonal Subspace**. | Bắt được cả dấu vết cấu trúc tầm trung lẫn ngữ nghĩa bậc cao cho các mô hình sinh ảnh thế hệ mới (Flux, Sora/Veo frame, GPT-4o Image). |
| **4** | **Mở rộng sang Khoanh vùng Chỉnh sửa AI Cục bộ (*Tampering Localization*)** | Giữ bản đồ đặc trưng không gian trước lớp gộp (`7×7` hoặc `14×14`) kết hợp trượt cửa sổ đa tỷ lệ để xuất ra **Bản đồ nhiệt (*Heatmap* / *Segmentation Mask*)** chỉ rõ vùng pixel nào trên ảnh thật đã bị AI can thiệp. | Giải quyết bài toán ảnh thật bị chỉnh sửa một phần bằng *Photoshop Generative Fill* hoặc hoán đổi khuôn mặt. |
| **5** | **Tối ưu hóa Mô hình Nhẹ & Đóng gói API / Web App Kiểm chứng Thực tế** | Xuất toàn bộ 3 nhánh + `Adaptive Gate Fusion` sang chuẩn **`ONNX Runtime` / `TensorRT FP16`** (chạy song song 3 luồng), tích hợp thành tiện ích trình duyệt (*Browser Extension*) hoặc Web API chấm điểm kèm biểu đồ giải thích đóng góp của 3 cổng $g_{\text{spatial}}, g_{\text{semantic}}, g_{\text{spectral}}$. | Giảm độ trễ suy luận xuống `< 30 ms/ảnh`, sẵn sàng triển khai thành công cụ hỗ trợ kiểm chứng tin giả thực tế. |
