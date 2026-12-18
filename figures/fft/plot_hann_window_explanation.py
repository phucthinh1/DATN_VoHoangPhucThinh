# -*- coding: utf-8 -*-
"""
Minh họa trực quan 6 khung (2x3) tác dụng của cửa sổ 2D Hann trên ĐÚNG 1 ảnh 224x224:
- Hàng 1 (GĐ 1 - Không dùng 2D Hann): Ảnh gốc -> Độ sáng dọc đường cắt ngang (2 mép lệch nhau) -> Phổ 2D FFT bị vệt chữ thập giả.
- Hàng 2 (GĐ 2 - Có dùng 2D Hann): Ảnh sau nhân 2D Hann (4 mép mờ dần về 0) -> Độ sáng dọc cùng đường cắt (2 mép về 0 mượt) -> Phổ 2D FFT sạch vệt chữ thập.
"""
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

DATA_ROOT = r"D:\nam_4\DATN\dataset\Defactify_dataset"
OUT_PATH = r"D:\nam_4\DATN\figures\fft\fft_hann_window_demo.png"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)


def center_crop_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    left = max(0, (w - 224) // 2)
    top = max(0, (h - 224) // 2)
    return img.crop((left, top, left + 224, top + 224))


# 1. Chọn 1 ảnh MS_COCO thật có chênh lệch độ sáng rõ giữa các mép đối diện
df = pd.read_csv(os.path.join(DATA_ROOT, "metadata.csv"))
real_df = df[(df["split"] == "train") & (df["model_name"] == "MS_COCO")].head(120)

best_score = -1.0
best_luma = None
best_file = None

for fp in real_df["filepath"]:
    full_p = os.path.join(DATA_ROOT, fp)
    if not os.path.exists(full_p):
        continue
    with Image.open(full_p) as im:
        if im.width < 224 or im.height < 224:
            continue
        crop = center_crop_224(im.convert("RGB"))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        lr_jump = float(np.mean(np.abs(luma[:, 0] - luma[:, -1])))
        tb_jump = float(np.mean(np.abs(luma[0, :] - luma[-1, :])))
        score = min(lr_jump, tb_jump) + 0.5 * (lr_jump + tb_jump)
        if score > best_score:
            best_score = score
            best_luma = luma
            best_file = fp

print(f"Selected sample: {best_file} (edge jump score={best_score:.4f})")

# Chọn hàng ngang gần giữa ảnh (trong khoảng y = 80..144) có độ lệch trái-phải rõ nhất
mid_rows = np.arange(80, 145)
row_jumps = np.abs(best_luma[mid_rows, 0] - best_luma[mid_rows, -1])
cut_y = int(mid_rows[int(np.argmax(row_jumps))])
print(f"Horizontal profile row y = {cut_y}, left={best_luma[cut_y, 0]:.3f}, right={best_luma[cut_y, -1]:.3f}")

# 2. Tính cửa sổ 2D Hann đúng như pre_processing_FFT.py
w1d = torch.hann_window(224, periodic=False, dtype=torch.float32)
hann_1d = w1d.numpy()
hann_2d = torch.outer(w1d, w1d).numpy()  # (224, 224)

luma_no_hann_dc = best_luma - best_luma.mean()
luma_with_hann = best_luma * hann_2d
luma_with_hann_dc = luma_with_hann - luma_with_hann.mean()


def compute_log_spectrum(plane: np.ndarray) -> np.ndarray:
    f = np.fft.fftshift(np.fft.fft2(plane))
    spec = np.log1p(np.abs(f))
    spec[112, 112] = 0.0
    lo, hi = np.percentile(spec, [1.0, 99.6])
    return np.clip((spec - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


spec_no_hann = compute_log_spectrum(luma_no_hann_dc)
spec_with_hann = compute_log_spectrum(luma_with_hann_dc)

# 3. Vẽ hình 2x3 cực rõ ràng (mỗi hàng chỉ thao tác trên ĐÚNG 1 ảnh 224x224)
fig, axes = plt.subplots(
    2, 3,
    figsize=(15.0, 8.8),
    dpi=300,
    gridspec_kw={"width_ratios": [1.0, 1.28, 1.0]},
)
fig.patch.set_facecolor("#FFFFFF")

fig.suptitle(
    "Minh họa tác dụng của cửa sổ 2D Hann trong việc loại bỏ vệt chữ thập giả trên phổ 2D FFT",
    fontsize=14.5, fontweight="bold", color="#0F172A", y=0.975
)

x_axis = np.arange(224)
prof_raw = best_luma[cut_y, :]
prof_hann = luma_with_hann[cut_y, :]
hann_row_curve = hann_2d[cut_y, :]

# ================= HÀNG 1: KHÔNG DÙNG CỬA SỔ 2D HANN =================
# (a) Ảnh Y' gốc 224x224
ax = axes[0, 0]
ax.imshow(best_luma, cmap="gray", vmin=0.0, vmax=1.0)
ax.axhline(cut_y, color="#EF4444", linestyle="--", linewidth=1.8)
ax.text(
    8, cut_y - 8, f"Đường cắt y = {cut_y}",
    color="#FFFFFF", fontsize=8.8, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#DC2626", edgecolor="none", alpha=0.88)
)
ax.set_title(
    "(a) Ảnh kênh sáng Y' gốc (224×224)\n4 cạnh viền bị cắt đột ngột",
    fontsize=10.5, fontweight="bold", color="#991B1B", pad=8
)
ax.set_ylabel("GIAI ĐOẠN 1\n(Không dùng 2D Hann)", fontsize=11, fontweight="bold", color="#B91C1C", labelpad=10)
ax.set_xticks([])
ax.set_yticks([])

# (b) Đồ thị độ sáng dọc đường cắt ngang y = cut_y (không Hann)
ax = axes[0, 1]
ax.plot(x_axis, prof_raw, color="#DC2626", linewidth=1.9, label="Độ sáng điểm ảnh gốc")
ax.scatter([0, 223], [prof_raw[0], prof_raw[-1]], color="#991B1B", s=65, zorder=5)
ax.axvline(0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.55)
ax.axvline(223, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.55)
ax.annotate(
    f"Mép trái = {prof_raw[0]:.2f}".replace(".", ","),
    xy=(0, prof_raw[0]), xytext=(10, 0.54),
    fontsize=8.8, fontweight="bold", color="#991B1B",
    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5")
)
ax.annotate(
    f"Mép phải = {prof_raw[-1]:.2f}".replace(".", ","),
    xy=(223, prof_raw[-1]), xytext=(145, 0.72),
    fontsize=8.8, fontweight="bold", color="#991B1B",
    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.4, connectionstyle="arc3,rad=-0.18"),
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5")
)
ax.text(
    112, 1.15,
    "Hai mép lệch độ sáng mạnh → tạo bước nhảy biên",
    ha="center", va="top", fontsize=8.9, fontweight="bold", color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEE2E2", edgecolor="#F87171")
)
ax.set_xlim(-8, 231)
ax.set_ylim(-0.08, 1.22)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Tọa độ ngang x (pixel)", fontsize=9.5)
ax.set_ylabel("Độ sáng chuẩn hóa [0, 1]", fontsize=9.5)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="white")
ax.set_title(
    f"(b) Độ sáng dọc đường cắt ngang (y = {cut_y})\nHai đầu mép ảnh chênh lệch lớn",
    fontsize=10.5, fontweight="bold", color="#991B1B", pad=8
)

# (c) Phổ 2D FFT không dùng Hann
ax = axes[0, 2]
ax.imshow(spec_no_hann, cmap="inferno")
ax.annotate(
    "Vệt chữ thập giả",
    xy=(112, 42), xytext=(116, 22),
    fontsize=8.7, fontweight="bold", color="#FFFFFF",
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.8),
    bbox=dict(boxstyle="round,pad=0.24", facecolor="#B91C1C", edgecolor="#FDE047", alpha=0.92)
)
ax.annotate(
    "",
    xy=(180, 112), xytext=(164, 34),
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.6),
)
ax.set_title(
    "(c) Phổ 2D FFT (Không dùng 2D Hann)\nXuất hiện 2 vệt sáng chữ thập giả che lấp phổ",
    fontsize=10.5, fontweight="bold", color="#991B1B", pad=8
)
ax.set_xticks([])
ax.set_yticks([])

# ================= HÀNG 2: CÓ NHÂN CỬA SỔ 2D HANN =================
# (d) Ảnh Y' sau khi nhân cửa sổ 2D Hann (224x224)
ax = axes[1, 0]
ax.imshow(luma_with_hann, cmap="gray", vmin=0.0, vmax=1.0)
ax.axhline(cut_y, color="#10B981", linestyle="--", linewidth=1.8)
ax.text(
    8, cut_y - 8, f"Đường cắt y = {cut_y}",
    color="#FFFFFF", fontsize=8.8, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#059669", edgecolor="none", alpha=0.88)
)
ax.set_title(
    "(d) Ảnh Y' sau khi nhân cửa sổ 2D Hann (224×224)\nVùng giữa giữ nguyên, 4 mép giảm mượt về 0",
    fontsize=10.5, fontweight="bold", color="#065F46", pad=8
)
ax.set_ylabel("GIAI ĐOẠN 2\n(Có nhân 2D Hann)", fontsize=11, fontweight="bold", color="#047857", labelpad=10)
ax.set_xticks([])
ax.set_yticks([])

# (e) Đồ thị độ sáng dọc cùng đường cắt sau khi nhân 2D Hann
ax = axes[1, 1]
ax.plot(x_axis, hann_row_curve, color="#64748B", linestyle="--", linewidth=1.7, label="Cửa sổ Hann (giữa ≈ 1, mép = 0)")
ax.plot(x_axis, prof_hann, color="#059669", linewidth=2.0, label="Độ sáng sau nhân 2D Hann")
ax.scatter([0, 223], [0.0, 0.0], color="#047857", s=65, zorder=5)
ax.annotate(
    "Mép trái = 0,00",
    xy=(0, 0.0), xytext=(4, 0.56),
    fontsize=8.8, fontweight="bold", color="#065F46",
    arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7")
)
ax.annotate(
    "Mép phải = 0,00",
    xy=(223, 0.0), xytext=(152, 0.56),
    fontsize=8.8, fontweight="bold", color="#065F46",
    arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7")
)
ax.text(
    112, 1.32,
    "Hai mép đều hạ mượt về 0 → không còn chênh lệch biên",
    ha="center", va="top", fontsize=8.9, fontweight="bold", color="#065F46",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#D1FAE5", edgecolor="#34D399")
)
ax.set_xlim(-8, 231)
ax.set_ylim(-0.08, 1.39)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Tọa độ ngang x (pixel)", fontsize=9.5)
ax.set_ylabel("Độ sáng chuẩn hóa [0, 1]", fontsize=9.5)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=2, fontsize=7.9, frameon=True, facecolor="white", columnspacing=0.9, handlelength=1.8)
ax.set_title(
    f"(e) Độ sáng sau nhân 2D Hann (y = {cut_y})\nHai đầu mép giảm liên tục về cùng mức 0",
    fontsize=10.5, fontweight="bold", color="#065F46", pad=8
)

# (f) Phổ 2D FFT có dùng 2D Hann
ax = axes[1, 2]
ax.imshow(spec_with_hann, cmap="inferno")
ax.text(
    112, 22,
    "Vệt chữ thập giả biến mất",
    ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#047857", edgecolor="#6EE7B7", alpha=0.92)
)
ax.set_title(
    "(f) Phổ 2D FFT (Có dùng 2D Hann)\nXóa sạch vệt chữ thập giả, lộ rõ phổ tần số thật",
    fontsize=10.5, fontweight="bold", color="#065F46", pad=8
)
ax.set_xticks([])
ax.set_yticks([])

# Viền khung gọn đồng nhất
for r in range(2):
    for c in range(3):
        for spine in axes[r, c].spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.1)

plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.935], w_pad=1.6, h_pad=2.4)
plt.savefig(OUT_PATH, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", OUT_PATH)


# ==============================================================================
# 4. XUẤT TỪNG ẢNH RIÊNG CHO TỪNG BƯỚC GIẢI THÍCH (LƯU TRONG figures/fft/hann_steps/)
# ==============================================================================
STEPS_DIR = r"D:\nam_4\DATN\figures\fft\hann_steps"
os.makedirs(STEPS_DIR, exist_ok=True)


def _style_border(ax, color="#CBD5E1", lw=1.2):
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


# --- BƯỚC 1: Minh họa 1D vì sao 2D FFT coi ảnh lặp tuần hoàn (2 chu kỳ nối tiếp nhau) ---
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.0, 6.8), dpi=300, sharex=True)
fig.patch.set_facecolor("#FFFFFF")
fig.suptitle(
    "Bước 1: Vì sao 2D FFT coi ảnh lặp tuần hoàn? (Minh họa 2 chu kỳ liên tiếp trên 1 hàng ảnh)",
    fontsize=13, fontweight="bold", color="#0F172A", y=0.97
)

x_2p = np.arange(448)
prof_raw_2p = np.concatenate([prof_raw, prof_raw])
prof_hann_2p = np.concatenate([prof_hann, prof_hann])
hann_2p = np.concatenate([hann_row_curve, hann_row_curve])

# Hàng trên: Không Hann -> nhảy vọt tại x = 224
ax_top.axvspan(0, 223, color="#FEF2F2", alpha=0.4)
ax_top.axvspan(224, 447, color="#FFF7ED", alpha=0.5)
ax_top.plot(x_2p[:224], prof_raw_2p[:224], color="#DC2626", linewidth=2.0, label="Chu kỳ 1: Ảnh gốc\n (x = 0 → 223)")
ax_top.plot(x_2p[224:], prof_raw_2p[224:], color="#EA580C", linewidth=1.8, linestyle="--", label="Chu kỳ 2: Bản lặp FFT\n (x = 224 → 447)")
ax_top.plot([223, 224], [prof_raw[-1], prof_raw[0]], color="#991B1B", linewidth=2.8)
ax_top.axvline(223.5, color="#991B1B", linestyle=":", linewidth=1.6)
ax_top.scatter([223, 224], [prof_raw[-1], prof_raw[0]], color="#991B1B", s=70, zorder=6)
ax_top.annotate(
    f"Chênh lệch tại chỗ nối\nMép phải ({prof_raw[-1]:.2f})\n → Mép trái ({prof_raw[0]:.2f})".replace(".", ","),
    xy=(223.5, 0.52), xytext=(172, 0.88),
    ha="center", va="center",
    fontsize=8.9, fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.8))
ax_top.set_ylabel("Độ sáng [0, 1]", fontsize=10)
ax_top.set_ylim(-0.08, 1.24)
ax_top.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_top.grid(True, linestyle="--", alpha=0.35)
ax_top.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95)


# Hàng dưới: Có Hann -> nối mượt tại 0,00
ax_bot.axvspan(0, 223, color="#ECFDF5", alpha=0.4)
ax_bot.axvspan(224, 447, color="#F0FDFA", alpha=0.5)
ax_bot.plot(x_2p[:224], prof_hann_2p[:224], color="#059669", linewidth=2.0, label="Chu kỳ 1: Ảnh gốc × 2D Hann")
ax_bot.plot(x_2p[224:], prof_hann_2p[224:], color="#0D9488", linewidth=1.8, linestyle="--", label="Chu kỳ 2: Bản lặp FFT")
ax_bot.plot(x_2p, hann_2p, color="#64748B", linestyle=":", linewidth=1.6, label="Phép toán Hann lặp tuần hoàn")
ax_bot.axvline(223.5, color="#047857", linestyle=":", linewidth=1.6)
ax_bot.scatter([223, 224], [0.0, 0.0], color="#047857", s=70, zorder=6)
ax_bot.annotate(
    "Nối liền mượt tại 0,00 → 0,00\nKhông còn bước nhảy đứt gãy",
    xy=(223.5, 0.04), xytext=(223.5, 0.90),
    ha="center", va="center",
    fontsize=8.9, fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.8)
)
ax_bot.set_xlabel("Tọa độ ngang qua 2 chu kỳ lặp (pixel)", fontsize=10)
ax_bot.set_ylabel("Độ sáng [0, 1]", fontsize=10)
ax_bot.set_xlim(-6, 453)
ax_bot.set_ylim(-0.08, 1.24)
ax_bot.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_bot.grid(True, linestyle="--", alpha=0.35)
ax_bot.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)


plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.935], h_pad=1.6)
p1 = os.path.join(STEPS_DIR, "step1_periodic_wave_1d.png")
plt.savefig(p1, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p1)

# --- BƯỚC 2: Ảnh đơn gốc 224x224 (Không dùng Hann) ---
fig, ax = plt.subplots(figsize=(5.8, 5.8), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.imshow(best_luma, cmap="gray", vmin=0.0, vmax=1.0)
ax.set_title(
    "Bước 2 (Không Hann): Ảnh đơn Y' gốc (224×224)\nNhìn riêng 1 ảnh chưa thấy chỗ nối mép đối diện",
    fontsize=11, fontweight="bold", color="#991B1B", pad=10
)
ax.text(8, 112, "Mép trái\n(sáng)", color="#FFFFFF", fontsize=9, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#DC2626", alpha=0.88))
ax.text(216, 112, "Mép phải\n(tối)", color="#FFFFFF", fontsize=9, fontweight="bold", va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#DC2626", alpha=0.88))
ax.set_xticks([])
ax.set_yticks([])
_style_border(ax, "#EF4444", 2.0)
plt.tight_layout()
p2 = os.path.join(STEPS_DIR, "step2_single_image_no_hann.png")
plt.savefig(p2, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p2)

# --- BƯỚC 3: Ghép minh họa 2x2 (Không dùng Hann) phơi bày 2 đường đứt gãy ---
tile_no_hann = np.tile(best_luma, (2, 2))
fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.imshow(tile_no_hann, cmap="gray", vmin=0.0, vmax=1.0)
ax.axvline(223.5, color="#EF4444", linestyle="--", linewidth=2.2)
ax.axhline(223.5, color="#EF4444", linestyle="--", linewidth=2.2)

for (cx, cy, label_txt) in [
    (12, 16, "Bản gốc (1)"),
    (236, 16, "Bản lặp ngang (2)"),
    (12, 240, "Bản lặp dọc (3)"),
    (236, 240, "Bản lặp chéo (4)"),
]:
    ax.text(cx, cy, label_txt, color="#FFFFFF", fontsize=8.5, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", alpha=0.72))

ax.annotate(
    "Đường đứt gãy dọc\n(Mép phải nối mép trái)",
    xy=(223.5, 118), xytext=(246, 86),
    fontsize=8.8, fontweight="bold", color="#FFFFFF",
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.8),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#B91C1C", edgecolor="#FDE047", alpha=0.92)
)
ax.annotate(
    "Đường đứt gãy ngang\n(Mép dưới nối mép trên)",
    xy=(118, 223.5), xytext=(22, 305),
    fontsize=8.8, fontweight="bold", color="#FFFFFF",
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.8),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#B91C1C", edgecolor="#FDE047", alpha=0.92)
)
ax.set_title(
    "Bước 3 (Không Hann): Mô phỏng lặp tuần hoàn 2×2\nLộ rõ 2 đường đứt gãy vuông góc giữa các mép đối diện",
    fontsize=10.8, fontweight="bold", color="#991B1B", pad=10
)
ax.set_xticks([])
ax.set_yticks([])
_style_border(ax, "#CBD5E1", 1.2)
plt.tight_layout()
p3 = os.path.join(STEPS_DIR, "step3_tile2x2_no_hann.png")
plt.savefig(p3, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p3)

# --- BƯỚC 4: Phổ 2D FFT (Không dùng Hann) bị vệt sáng chữ thập giả ---
fig, ax = plt.subplots(figsize=(5.8, 5.8), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.imshow(spec_no_hann, cmap="inferno")
ax.annotate(
    "Vệt chữ thập giả\n(do 2 đường đứt gãy biên)",
    xy=(112, 42), xytext=(116, 20),
    fontsize=8.8, fontweight="bold", color="#FFFFFF",
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.8),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#B91C1C", edgecolor="#FDE047", alpha=0.92)
)
ax.annotate(
    "",
    xy=(182, 112), xytext=(164, 25),
    arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.7),
)
ax.set_title(
    "Bước 4 (Không Hann): Phổ 2D FFT kết quả\nHai vệt sáng chữ thập mạnh che lấp phổ thật",
    fontsize=10.8, fontweight="bold", color="#991B1B", pad=10
)
ax.set_xticks([])
ax.set_yticks([])
_style_border(ax, "#CBD5E1", 1.2)
plt.tight_layout()
p4 = os.path.join(STEPS_DIR, "step4_fft_no_hann.png")
plt.savefig(p4, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p4)

# --- BƯỚC 5: Phép nhân Ảnh gốc × Cửa sổ 2D Hann = Ảnh 4 mép mượt về 0 ---
fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.7), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
fig.suptitle(
    "Bước 5 (Có Hann): Nhân ảnh gốc với cửa sổ 2D Hann để đưa 4 mép biên giảm mượt về 0",
    fontsize=12.5, fontweight="bold", color="#065F46", y=0.97
)

axs[0].imshow(best_luma, cmap="gray", vmin=0.0, vmax=1.0)
axs[0].set_title("Ảnh Y' gốc (224×224)", fontsize=10.5, fontweight="bold", color="#1E293B", pad=8)

im_h = axs[1].imshow(hann_2d, cmap="viridis", vmin=0.0, vmax=1.0)
axs[1].set_title("Cửa sổ 2D Hann (224×224)\nTâm = 1,0 → 4 mép = 0,0", fontsize=10.5, fontweight="bold", color="#065F46", pad=8)
cbar = fig.colorbar(im_h, ax=axs[1], fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8.5)

axs[2].imshow(luma_with_hann, cmap="gray", vmin=0.0, vmax=1.0)
axs[2].set_title("Ảnh sau khi nhân 2D Hann\nGiữa giữ nguyên, 4 mép mờ dần về 0", fontsize=10.5, fontweight="bold", color="#065F46", pad=8)

for a in axs:
    a.set_xticks([])
    a.set_yticks([])
    _style_border(a, "#CBD5E1", 1.2)

# Ký hiệu phép toán × và = giữa các khung
fig.text(0.342, 0.48, "×", fontsize=26, fontweight="bold", color="#0F172A", ha="center", va="center")
fig.text(0.678, 0.48, "=", fontsize=26, fontweight="bold", color="#0F172A", ha="center", va="center")

plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.90], w_pad=3.2)
p5 = os.path.join(STEPS_DIR, "step5_multiply_2d_hann.png")
plt.savefig(p5, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p5)

# --- BƯỚC 6: Ghép minh họa 2x2 (Sau khi nhân 2D Hann) ---
tile_with_hann = np.tile(luma_with_hann, (2, 2))
fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.imshow(tile_with_hann, cmap="gray", vmin=0.0, vmax=1.0)
ax.axvline(223.5, color="#10B981", linestyle="--", linewidth=1.8, alpha=0.85)
ax.axhline(223.5, color="#10B981", linestyle="--", linewidth=1.8, alpha=0.85)

for (cx, cy, label_txt) in [
    (12, 16, "Bản gốc × Hann (1)"),
    (236, 16, "Lặp ngang (2)"),
    (12, 240, "Lặp dọc (3)"),
    (236, 240, "Lặp chéo (4)"),
]:
    ax.text(cx, cy, label_txt, color="#FFFFFF", fontsize=8.5, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#064E3B", alpha=0.78))

ax.annotate(
    "Mép đen (0) nối liền mép đen (0)\nKhông còn đường đứt gãy biên",
    xy=(223.5, 223.5), xytext=(110, 355),
    fontsize=9.0, fontweight="bold", color="#FFFFFF",
    arrowprops=dict(arrowstyle="->", color="#6EE7B7", lw=1.8),
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#047857", edgecolor="#6EE7B7", alpha=0.92)
)
ax.set_title(
    "Bước 6 (Có Hann): Mô phỏng lặp tuần hoàn 2×2\n4 mép đều về 0 nên vùng tiếp giáp liên tục mượt mà",
    fontsize=10.8, fontweight="bold", color="#065F46", pad=10
)
ax.set_xticks([])
ax.set_yticks([])
_style_border(ax, "#CBD5E1", 1.2)
plt.tight_layout()
p6 = os.path.join(STEPS_DIR, "step6_tile2x2_with_hann.png")
plt.savefig(p6, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p6)

# --- BƯỚC 7: Phổ 2D FFT (Có dùng Hann) sạch vệt chữ thập giả ---
fig, ax = plt.subplots(figsize=(5.8, 5.8), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.imshow(spec_with_hann, cmap="inferno")
ax.set_title(
    "Bước 7 (Có Hann): Phổ 2D FFT kết quả\nXóa sạch vệt chữ thập giả, lộ rõ phân bố tần số thật",
    fontsize=10.8, fontweight="bold", color="#065F46", pad=10
)
ax.set_xticks([])
ax.set_yticks([])
_style_border(ax, "#CBD5E1", 1.2)
plt.tight_layout()
p7 = os.path.join(STEPS_DIR, "step7_fft_with_hann.png")
plt.savefig(p7, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", p7)

