# -*- coding: utf-8 -*-
"""
Vẽ sơ đồ trực quan 2 dòng bắt đầu từ 1 ảnh gốc view_native (224x224):
  - Dòng 1: Giai đoạn 1 (1 kênh Y' thô -> 2D FFT 1 kênh -> CoordConv [x,y] + ResNet 2D -> 256-D)
  - Dòng 2: Giai đoạn 2 (4 kênh YCbCr + 2D Hann -> 2D FFT 4 kênh -> CoordConv [x,y,r] + Radial 1D (64 vòng) -> 256-D)
Toàn bộ ảnh trung gian, phổ 2D FFT và đường cong Radial 1D được tính trực tiếp từ mã nguồn thực tế của hệ thống.
"""
import os
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Import trực tiếp FFTPreprocessor và _build_radial_bins của đồ án
sys.path.insert(0, r"D:\nam_4\DATN\code\pre_processing\pre_processing_all_and_branchs")
sys.path.insert(0, r"D:\nam_4\DATN\code\system\branch")
from pre_processing_FFT import FFTPreprocessor
from FFT import _build_radial_bins

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

IMG_PATH = r"D:\nam_4\DATN\dataset\Defactify_dataset\train\real\group_00050_MS_COCO.jpg"
OUT_PATH = r"D:\nam_4\DATN\figures\fft\fft_stage1_vs_stage2_pipeline.png"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)


def center_crop_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    left = max(0, (w - 224) // 2)
    top = max(0, (h - 224) // 2)
    return img.crop((left, top, left + 224, top + 224))


def norm01(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(arr, [p_lo, p_hi])
    return np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def make_2x2_grid(imgs, pad=4, pad_val=1.0):
    h, w = imgs[0].shape
    grid = np.full((2 * h + pad, 2 * w + pad), pad_val, dtype=np.float32)
    grid[0:h, 0:w] = imgs[0]
    grid[0:h, w + pad:] = imgs[1]
    grid[h + pad:, 0:w] = imgs[2]
    grid[h + pad:, w + pad:] = imgs[3]
    return grid


# 1. Nạp ảnh gốc view_native (224x224)
with Image.open(IMG_PATH) as raw_im:
    crop_pil = center_crop_224(raw_im.convert("RGB"))
crop_rgb = np.asarray(crop_pil, dtype=np.float32) / 255.0

# 2. Chạy bộ tiền xử lý thật của Giai đoạn 1 & Giai đoạn 2
prep_s1 = FFTPreprocessor(mode="raw", use_hann=False, remove_dc=True, normalize=True)
prep_s2 = FFTPreprocessor(mode="ycbcr_residual", use_hann=True, remove_dc=True, normalize=True)

# Tín hiệu GĐ 1
luma_s1 = prep_s1._rgb_pil_to_luminance(crop_pil).numpy()
spec_s1 = prep_s1(crop_pil)[0].numpy()  # (224, 224)

# Tín hiệu GĐ 2 (4 kênh sau cửa sổ 2D Hann)
y_p, cb_p, cr_p = prep_s2._rgb_pil_to_ycbcr(crop_pil)
sig_y_raw = prep_s2._extract_signal(y_p, apply_gaussian_residual=False).numpy()
sig_y_res = prep_s2._extract_signal(y_p, apply_gaussian_residual=True).numpy()
sig_cb    = prep_s2._extract_signal(cb_p, apply_gaussian_residual=False).numpy()
sig_cr    = prep_s2._extract_signal(cr_p, apply_gaussian_residual=False).numpy()
spec_s2_4 = prep_s2(crop_pil).numpy()  # (4, 224, 224)

# Tính đường cong Radial 1D thật (64 vòng đồng tâm) trên 4 kênh phổ GĐ 2
bin_idx, bin_counts = _build_radial_bins(224, 224, 64)
x_t = torch.from_numpy(spec_s2_4).unsqueeze(0).float().reshape(1, 4, -1)
rad_sum = torch.zeros((1, 4, 64), dtype=torch.float32)
rad_sum.scatter_add_(2, bin_idx.view(1, 1, -1).expand(1, 4, -1), x_t)
radial_profiles = (rad_sum / bin_counts.view(1, 1, -1))[0].numpy()  # (4, 64)

# Lưới CoordConv [x, y] minh họa cho GĐ 1 (hiển thị 2 bản đồ x, y ghép cạnh nhau)
lin = np.linspace(-1.0, 1.0, 224, dtype=np.float32)
grid_x, grid_y = np.meshgrid(lin, lin)
coord_xy_vis = np.hstack([norm01(grid_x, 0, 100), np.ones((224, 6), dtype=np.float32), norm01(grid_y, 0, 100)])

# Ghép lưới 2x2 cho GĐ 2
s2_sig_grid = make_2x2_grid([
    norm01(sig_y_raw, 1, 99),
    norm01(sig_y_res, 2, 98),
    norm01(sig_cb, 1, 99),
    norm01(sig_cr, 1, 99),
], pad=6, pad_val=1.0)

s2_spec_grid = make_2x2_grid([
    norm01(spec_s2_4[0], 1, 99.5),
    norm01(spec_s2_4[1], 1, 99.5),
    norm01(spec_s2_4[2], 1, 99.5),
    norm01(spec_s2_4[3], 1, 99.5),
], pad=6, pad_val=1.0)

# ==============================================================================
# 3. DÀN TRANG FIGURE (18.4 x 9.8 inch, 300 DPI)
# ==============================================================================
fig = plt.figure(figsize=(18.4, 9.8), dpi=300, facecolor="#FFFFFF")
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")


def arrow(x1, y1, x2, y2, color="#334155", lw=2.0):
    bg.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=5
    )


def line(x1, y1, x2, y2, color="#334155", lw=2.0):
    bg.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", zorder=5)


# Tiêu đề tổng
bg.text(0.50, 0.962, "So sánh quy trình tiền xử lý và kiến trúc nhánh FFT CNN: Giai đoạn 1 và Giai đoạn 2",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0F172A")
bg.text(0.50, 0.928, "Cùng xuất phát từ một ô ảnh gốc view_native (224×224) — so sánh trực tiếp từng bước xử lý trên dữ liệu thực tế (Defactify)",
        ha="center", va="center", fontsize=10.2, color="#475569")

# Khung nền cho Dòng 1 (GĐ 1) và Dòng 2 (GĐ 2)
row1_box = FancyBboxPatch((0.205, 0.495), 0.775, 0.395, boxstyle="round,pad=0.008,rounding_size=0.015",
                          facecolor="#FFF7ED", edgecolor="#FB923C", linewidth=1.6, linestyle="--", zorder=1)
row2_box = FancyBboxPatch((0.205, 0.045), 0.775, 0.410, boxstyle="round,pad=0.008,rounding_size=0.015",
                          facecolor="#ECFDF5", edgecolor="#34D399", linewidth=1.6, linestyle="--", zorder=1)
bg.add_patch(row1_box)
bg.add_patch(row2_box)

bg.text(0.220, 0.868, "DÒNG 1 — GIAI ĐOẠN 1 (Phiên bản nền: Phổ 1 kênh thô, không Hann, không Radial)",
        ha="left", va="center", fontsize=11.5, fontweight="bold", color="#9A3412", zorder=3)
bg.text(0.220, 0.432, "DÒNG 2 — GIAI ĐOẠN 2 (Phiên bản cải tiến: Phổ 4 kênh YCbCr + Cửa sổ 2D Hann + CoordConv [x,y,r] + Nhánh hướng tâm Radial 1D)",
        ha="left", va="center", fontsize=11.5, fontweight="bold", color="#065F46", zorder=3)

# --- CỘT 0: ẢNH GỐC (GIỮA BÊN TRÁI) ---
ax_orig = fig.add_axes([0.022, 0.335, 0.140, 0.265])
ax_orig.imshow(crop_rgb)
ax_orig.set_xticks([]); ax_orig.set_yticks([])
for s in ax_orig.spines.values():
    s.set_edgecolor("#1D4ED8"); s.set_linewidth(2.2)
bg.text(0.092, 0.625, "Ảnh gốc đầu vào\nview_native (224×224)",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#1E3A8A")
bg.text(0.092, 0.315, "Cắt nguyên pixel gốc\n(Không Resize)",
        ha="center", va="top", fontsize=9.2, color="#334155")

# Mũi tên chữ Y từ Ảnh gốc -> Dòng 1 & Dòng 2
line(0.165, 0.468, 0.186, 0.468, color="#1D4ED8", lw=2.2)
line(0.186, 0.235, 0.186, 0.680, color="#1D4ED8", lw=2.2)
arrow(0.186, 0.680, 0.224, 0.680, color="#EA580C", lw=2.2)
arrow(0.186, 0.235, 0.224, 0.235, color="#059669", lw=2.2)

# ==============================================================================
# DÒNG 1: GIAI ĐOẠN 1 (y center ~ 0.680)
# ==============================================================================
# Bước 1: 1 kênh Y' thô
ax11 = fig.add_axes([0.230, 0.560, 0.135, 0.245])
ax11.imshow(luma_s1, cmap="gray", vmin=0, vmax=1)
ax11.set_xticks([]); ax11.set_yticks([])
for s in ax11.spines.values(): s.set_edgecolor("#EA580C"); s.set_linewidth(1.5)
bg.text(0.2975, 0.822, "Bước 1: 1 kênh độ sáng Y'", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#9A3412")
bg.text(0.2975, 0.542, "Ảnh xám Y' thô (1, 224, 224)\nKhông nhân cửa sổ Hann", ha="center", va="top", fontsize=8.6, color="#7C2D12")

arrow(0.370, 0.680, 0.408, 0.680, color="#EA580C", lw=2.0)

# Bước 2: Phổ 2D FFT 1 kênh
ax12 = fig.add_axes([0.414, 0.560, 0.135, 0.245])
ax12.imshow(norm01(spec_s1, 1, 99.5), cmap="inferno")
ax12.set_xticks([]); ax12.set_yticks([])
for s in ax12.spines.values(): s.set_edgecolor("#EA580C"); s.set_linewidth(1.5)
bg.text(0.4815, 0.822, "Bước 2: Phổ 2D FFT (1 kênh)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#9A3412")
bg.text(0.4815, 0.542, "Khử DC + Log1p + Z-score\nLộ vệt chữ thập rò rỉ biên", ha="center", va="top", fontsize=8.6, color="#B91C1C", fontweight="bold")

arrow(0.554, 0.680, 0.592, 0.680, color="#EA580C", lw=2.0)

# Bước 3: CoordConv [x, y] + ResNet 2D (không Radial)
ax13 = fig.add_axes([0.598, 0.595, 0.175, 0.170])
ax13.imshow(coord_xy_vis, cmap="coolwarm", aspect="auto")
ax13.set_xticks([]); ax13.set_yticks([])
ax13.text(112, 112, "Kênh tọa độ X", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A",
          bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", alpha=0.82, ec="none"))
ax13.text(342, 112, "Kênh tọa độ Y", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A",
          bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", alpha=0.82, ec="none"))
for s in ax13.spines.values(): s.set_edgecolor("#EA580C"); s.set_linewidth(1.5)
bg.text(0.6855, 0.822, "Bước 3: CoordConv [x, y] + ResNet 2D", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#9A3412")
bg.text(0.6855, 0.578, "Ghép 2 kênh [x, y] → (3, 224, 224)\nStem (s=1) → 4 ResStages → [GAP ‖ GMP]\n(Không có nhánh hướng tâm 1D)",
        ha="center", va="top", fontsize=8.5, color="#7C2D12", linespacing=1.28)

arrow(0.779, 0.680, 0.812, 0.680, color="#EA580C", lw=2.0)

# Bước 4: Hộp kết quả GĐ 1
out1 = FancyBboxPatch((0.818, 0.575), 0.148, 0.210, boxstyle="round,pad=0.008,rounding_size=0.012",
                      facecolor="#FFEDD5", edgecolor="#C2410C", linewidth=1.8, zorder=3)
bg.add_patch(out1)
bg.text(0.892, 0.742, "Đầu ra Giai đoạn 1", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#9A3412", zorder=4)
bg.text(0.892, 0.655, "• Vector: 256-D\n• 5.317.409 tham số\n• Ảnh sạch (không Aug)\n• Real FPR: 13,26%",
        ha="center", va="center", fontsize=8.8, color="#7C2D12", linespacing=1.38, zorder=4)

# ==============================================================================
# DÒNG 2: GIAI ĐOẠN 2 (y center ~ 0.235)
# ==============================================================================
# Bước 1: 4 kênh YCbCr + 2D Hann (lưới 2x2)
ax21 = fig.add_axes([0.230, 0.115, 0.135, 0.245])
ax21.imshow(s2_sig_grid, cmap="gray", vmin=0, vmax=1)
ax21.set_xticks([]); ax21.set_yticks([])
for s in ax21.spines.values(): s.set_edgecolor("#059669"); s.set_linewidth(1.5)
for (tx, ty, lbl) in [(56, 20, "Y'"), (286, 20, "Y' - Blur"), (56, 250, "Cb"), (286, 250, "Cr")]:
    ax21.text(tx, ty, lbl, ha="center", va="top", fontsize=7.5, fontweight="bold", color="#FFFFFF",
              bbox=dict(boxstyle="round,pad=0.15", fc="#065F46", alpha=0.82, ec="none"))
bg.text(0.2975, 0.376, "Bước 1: 4 kênh YCbCr + 2D Hann", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#065F46")
bg.text(0.2975, 0.098, "4 kênh (Y', Y'-Blur, Cb, Cr) + Aug*\nNhân cửa sổ Hann mờ về 0 tại biên", ha="center", va="top", fontsize=8.5, color="#064E3B")

arrow(0.370, 0.235, 0.408, 0.235, color="#059669", lw=2.0)

# Bước 2: Phổ 2D FFT 4 kênh (lưới 2x2)
ax22 = fig.add_axes([0.414, 0.115, 0.135, 0.245])
ax22.imshow(s2_spec_grid, cmap="inferno")
ax22.set_xticks([]); ax22.set_yticks([])
for s in ax22.spines.values(): s.set_edgecolor("#059669"); s.set_linewidth(1.5)
for (tx, ty, lbl) in [(56, 20, "FFT Y'"), (286, 20, "FFT Res"), (56, 250, "FFT Cb"), (286, 250, "FFT Cr")]:
    ax22.text(tx, ty, lbl, ha="center", va="top", fontsize=7.2, fontweight="bold", color="#FFFFFF",
              bbox=dict(boxstyle="round,pad=0.15", fc="#0F172A", alpha=0.78, ec="none"))
bg.text(0.4815, 0.376, "Bước 2: Phổ 2D FFT (4 kênh)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#065F46")
bg.text(0.4815, 0.098, "Tensor (4, 224, 224) chuẩn Z-score\nXóa sạch vệt chữ thập rò rỉ biên", ha="center", va="top", fontsize=8.5, color="#047857", fontweight="bold")

arrow(0.553, 0.235, 0.583, 0.235, color="#059669", lw=2.0)

# Bước 3: Đồ thị thực tế đường cong Radial 1D (64 vòng) + CoordConv [x, y, r]
ax23 = fig.add_axes([0.618, 0.158, 0.156, 0.195])
bins = np.arange(64)
ax23.plot(bins, radial_profiles[0], label="Y'", color="#0F172A", lw=1.6)
ax23.plot(bins, radial_profiles[1], label="Y'-Blur", color="#DC2626", lw=1.5)
ax23.plot(bins, radial_profiles[2], label="Cb", color="#2563EB", lw=1.4)
ax23.plot(bins, radial_profiles[3], label="Cr", color="#059669", lw=1.4)
ax23.set_facecolor("#FFFFFF")
ax23.grid(True, linestyle="--", alpha=0.4)
ax23.set_xlabel("Bán kính tần số r (64 vòng)", fontsize=7.8, fontweight="bold", color="#064E3B", labelpad=2)
ax23.set_ylabel("Biên độ chuẩn", fontsize=7.5, color="#064E3B", labelpad=2)
ax23.tick_params(labelsize=7.2)
ax23.legend(loc="upper right", fontsize=6.8, ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.88)
for s in ax23.spines.values(): s.set_edgecolor("#059669"); s.set_linewidth(1.4)

bg.text(0.696, 0.376, "Bước 3: CoordConv [x,y,r] + Radial 1D", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#065F46")
bg.text(0.696, 0.100, "2D CNN (512-D) ‖ Radial Conv1d (128-D)\nGhép thành 640-D → Chiếu 256-D",
        ha="center", va="top", fontsize=8.5, color="#064E3B", linespacing=1.25)

arrow(0.782, 0.235, 0.812, 0.235, color="#059669", lw=2.0)

# Bước 4: Hộp kết quả GĐ 2
out2 = FancyBboxPatch((0.818, 0.130), 0.148, 0.210, boxstyle="round,pad=0.008,rounding_size=0.012",
                      facecolor="#D1FAE5", edgecolor="#047857", linewidth=1.8, zorder=3)
bg.add_patch(out2)
bg.text(0.892, 0.297, "Đầu ra Giai đoạn 2", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#065F46", zorder=4)
bg.text(0.892, 0.210, "• Vector: 256-D\n• 5.374.817 tham số\n• Có Aug (JPEG/Blur/Jitter)\n• Real FPR: 6,95% (-50%)",
        ha="center", va="center", fontsize=8.8, color="#064E3B", linespacing=1.38, zorder=4)

# Chú thích chân hình
bg.text(0.50, 0.015,
        "Ghi chú: (*) Aug = Tăng cường suy giảm chất lượng ảnh khi huấn luyện GĐ 2 (JPEG p=0,5; Gaussian Blur p=0,25; Resize Jitter p=0,2). Hình minh họa tính trực tiếp trên ảnh mẫu group_00050_MS_COCO.jpg.",
        ha="center", va="center", fontsize=8.5, style="italic", color="#475569")

plt.savefig(OUT_PATH, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", OUT_PATH)

# ==============================================================================
# 4. XUẤT 4 ẢNH LẺ SẠCH (300 DPI) CHO TỪNG KHỐI TIỀN XỬ LÝ
# ==============================================================================
PARTS_DIR = r"D:\nam_4\DATN\figures\fft\pipeline_parts"
os.makedirs(PARTS_DIR, exist_ok=True)


def _save_single_part(img_data, title, caption, border_col, out_name, cmap=None, vmin=None, vmax=None, labels_2x2=None):
    fig, ax = plt.subplots(figsize=(5.2, 5.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    if cmap is None:
        ax.imshow(img_data)
    else:
        ax.imshow(img_data, cmap=cmap, vmin=vmin, vmax=vmax)
    if labels_2x2:
        for (tx, ty, lbl, bgc) in labels_2x2:
            ax.text(tx, ty, lbl, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#FFFFFF",
                    bbox=dict(boxstyle="round,pad=0.2", fc=bgc, alpha=0.86, ec="none"))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(border_col)
        s.set_linewidth(2.0)
    if title:
        ax.set_title(title, fontsize=11.2, fontweight="bold", color=border_col, pad=10)
    if caption:
        ax.set_xlabel(caption, fontsize=9.8, color="#334155", labelpad=8)
    plt.tight_layout()
    out_p = os.path.join(PARTS_DIR, out_name)
    plt.savefig(out_p, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)
    print("Saved part:", out_p)


_save_single_part(
    crop_rgb,
    "Ảnh gốc đầu vào view_native (224×224)",
    "Cắt nguyên điểm ảnh gốc (không Resize)",
    "#1D4ED8",
    "part1_view_native_rgb.png",
)
_save_single_part(
    luma_s1,
    "Giai đoạn 1 — 1 kênh độ sáng Y'",
    "Ảnh xám Y' thô (1, 224, 224), không nhân cửa sổ Hann",
    "#C2410C",
    "part2_stage1_1ch_y.png",
    cmap="gray", vmin=0, vmax=1,
)
_save_single_part(
    norm01(spec_s1, 1, 99.5),
    "Giai đoạn 1 — Phổ 2D FFT (1 kênh)",
    "Khử DC + Log1p + Instance Z-score (lộ vệt chữ thập rò rỉ biên)",
    "#C2410C",
    "part3_stage1_fft_1ch.png",
    cmap="inferno",
)
# 4 kênh YCbCr + Residual CHƯA nhân 2D Hann (để đối chiếu trước/sau cửa sổ Hann)
prep_s2_nohann = FFTPreprocessor(mode="ycbcr_residual", use_hann=False, remove_dc=True, normalize=True)
y_nh, cb_nh, cr_nh = prep_s2_nohann._rgb_pil_to_ycbcr(crop_pil)
sig_y_raw_nh = prep_s2_nohann._extract_signal(y_nh, apply_gaussian_residual=False).numpy()
sig_y_res_nh = prep_s2_nohann._extract_signal(y_nh, apply_gaussian_residual=True).numpy()
sig_cb_nh    = prep_s2_nohann._extract_signal(cb_nh, apply_gaussian_residual=False).numpy()
sig_cr_nh    = prep_s2_nohann._extract_signal(cr_nh, apply_gaussian_residual=False).numpy()
s2_sig_grid_nohann = make_2x2_grid([
    norm01(sig_y_raw_nh, 1, 99),
    norm01(sig_y_res_nh, 2, 98),
    norm01(sig_cb_nh, 1, 99),
    norm01(sig_cr_nh, 1, 99),
], pad=6, pad_val=1.0)

_save_single_part(
    s2_sig_grid_nohann,
    "Giai đoạn 2 — 4 kênh YCbCr + Residual (Chưa nhân 2D Hann)",
    "4 kênh (Y', Y'-Blur, Cb, Cr) trước khi nhân cửa sổ 2D Hann",
    "#0F766E",
    "part4a_stage2_4ch_ycbcr_no_hann.png",
    cmap="gray", vmin=0, vmax=1,
    labels_2x2=[(56, 20, "Y'", "#0F766E"), (286, 20, "Y' - Blur", "#0F766E"),
                (56, 250, "Cb", "#0F766E"), (286, 250, "Cr", "#0F766E")],
)

_save_single_part(
    s2_sig_grid,
    "Giai đoạn 2 — 4 kênh YCbCr + Cửa sổ 2D Hann",
    "4 kênh (Y', Y'-Blur, Cb, Cr) đã nhân 2D Hann mờ về 0 tại biên",
    "#047857",
    "part4_stage2_4ch_ycbcr_hann.png",
    cmap="gray", vmin=0, vmax=1,
    labels_2x2=[(56, 20, "Y'", "#065F46"), (286, 20, "Y' - Blur", "#065F46"),
                (56, 250, "Cb", "#065F46"), (286, 250, "Cr", "#065F46")],
)

