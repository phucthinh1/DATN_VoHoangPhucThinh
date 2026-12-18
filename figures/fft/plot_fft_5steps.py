# -*- coding: utf-8 -*-
"""
Trực quan hóa từng bước trong quy trình 5 bước chuyển đổi 1 kênh ảnh (224x224)
sang ảnh phổ biên độ chuẩn hóa cho nhánh FFT CNN:
  Đầu vào (Y' × 2D Hann)
  -> Bước 1: Biến đổi 2D FFT (biên độ |F|, tần số thấp nằm ở 4 góc)
  -> Bước 2: Dịch tâm phổ fftshift (tần số thấp gom về tâm (112, 112), biên vẫn tối do chưa lấy log)
  -> Bước 3: Nén biên độ thang logarit log(1 + |F|) (hiện rõ vùng tần số cao, điểm tâm DC vẫn rất lớn)
  -> Bước 4: Loại bỏ thành phần DC (trừ trung bình + gán tâm (112, 112) = 0)
  -> Bước 5: Chuẩn hóa độc lập Instance Z-score (mean = 0, std = 1)

Xuất:
  1. Ảnh tổng hợp 2x3: figures/fft/fft_5steps_overview.png
  2. 6 ảnh riêng lẻ từng bước: figures/fft/fft_5steps/step0..step5.png
"""
import os
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

IMG_PATH = r"D:\nam_4\DATN\dataset\Defactify_dataset\train\real\group_00050_MS_COCO.jpg"
OUT_OVERVIEW = r"D:\nam_4\DATN\figures\fft\fft_5steps_overview.png"
STEPS_DIR = r"D:\nam_4\DATN\figures\fft\fft_5steps"
os.makedirs(STEPS_DIR, exist_ok=True)


def center_crop_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    left = max(0, (w - 224) // 2)
    top = max(0, (h - 224) // 2)
    return img.crop((left, top, left + 224, top + 224))


# 1. Đọc ảnh mẫu và chuẩn bị 1 kênh Y' đã nhân cửa sổ 2D Hann
with Image.open(IMG_PATH) as im:
    crop = center_crop_224(im.convert("RGB"))

arr = np.asarray(crop, dtype=np.float32) / 255.0
luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

w1d = torch.hann_window(224, periodic=False, dtype=torch.float32)
hann_2d = torch.outer(w1d, w1d).numpy()
inp_channel = (luma * hann_2d).astype(np.float32)  # (224, 224)

# 2. Thực thi tuần tự 5 bước (giữ float32 đúng như pre_processing_FFT.py)
# Bước 1: 2D FFT (trên tín hiệu chưa khử DC để thấy rõ đỉnh DC ở bước 1-3)
fft_raw = np.fft.fft2(inp_channel)
mag_raw = np.abs(fft_raw)

# Bước 2: Dịch tâm phổ (fftshift)
fft_shifted = np.fft.fftshift(fft_raw)
mag_shifted = np.abs(fft_shifted)

# Bước 3: Lấy biên độ theo thang logarit log(1 + |F|) (chưa khử DC -> điểm tâm (112, 112) có giá trị rất lớn)
log_mag_with_dc = np.log1p(mag_shifted)
dc_val_before = float(log_mag_with_dc[112, 112])

# Bước 4: Loại bỏ thành phần DC (trừ trung bình tín hiệu trước FFT + gán tâm (112, 112) = 0 như pre_processing_FFT.py)
sig_no_dc = inp_channel - inp_channel.mean()
log_mag_no_dc = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(sig_no_dc))))
log_mag_no_dc[112, 112] = 0.0
dc_val_after = float(log_mag_no_dc[112, 112])

# Bước 5: Chuẩn hóa độc lập theo từng ảnh (Instance Z-score)
mu_s4 = float(log_mag_no_dc.mean())
std_s4 = float(log_mag_no_dc.std())
spec_zscore = (log_mag_no_dc - mu_s4) / std_s4
mu_s5 = float(spec_zscore.mean())
std_s5 = float(spec_zscore.std())

print(f"Input      : min={inp_channel.min():.3f}, max={inp_channel.max():.3f}, mean={inp_channel.mean():.3f}")
print(f"Step 1 |F| : min={mag_raw.min():.2f}, max={mag_raw.max():.2f}, corner(0,0)={mag_raw[0,0]:.2f}")
print(f"Step 2 shf : min={mag_shifted.min():.2f}, max={mag_shifted.max():.2f}, center(112,112)={mag_shifted[112,112]:.2f}")
print(f"Step 3 log : min={log_mag_with_dc.min():.2f}, max={log_mag_with_dc.max():.2f}, center DC={dc_val_before:.2f}")
print(f"Step 4 noDC: min={log_mag_no_dc.min():.2f}, max={log_mag_no_dc.max():.2f}, mean={mu_s4:.2f}, std={std_s4:.2f}, center={dc_val_after:.2f}")
print(f"Step 5 Z   : min={spec_zscore.min():.2f}, max={spec_zscore.max():.2f}, mean={mu_s5:.2f}, std={std_s5:.2f}")


def fmt(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def style_border(ax, color="#CBD5E1", lw=1.2):
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


def draw_panel(ax, fig, step_idx: int, standalone: bool = False):
    title_fs = 11.2 if standalone else 10.2
    badge_fs = 8.6 if standalone else 7.8
    cbar_pad = 0.035 if standalone else 0.03

    if step_idx == 0:
        im = ax.imshow(inp_channel, cmap="gray", vmin=0.0, vmax=1.0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        ax.set_title(
            "Đầu vào: Kênh ảnh Y' × 2D Hann (224×224)\nTín hiệu miền không gian trong [0, 1]",
            fontsize=title_fs, fontweight="bold", color="#0F172A", pad=8
        )
        ax.text(
            112, 206, f"mean = {fmt(inp_channel.mean())} | max = {fmt(inp_channel.max())}",
            ha="center", va="center", fontsize=badge_fs, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#1E293B", edgecolor="#94A3B8", alpha=0.88)
        )

    elif step_idx == 1:
        # Nén nhẹ mức hiển thị tuyến tính (vmin=0, vmax=percentile 99.85) để thấy chấm sáng ở 4 góc rõ
        vmax_lin = float(np.percentile(mag_raw, 99.85))
        im = ax.imshow(np.clip(mag_raw, 0, vmax_lin), cmap="inferno", vmin=0.0, vmax=vmax_lin)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        # Mũi tên chỉ 4 góc có tần số thấp
        for (tx, ty, bx, by) in [
            (10, 10, 56, 36),
            (213, 10, 168, 36),
            (10, 213, 56, 188),
            (213, 213, 168, 188),
        ]:
            ax.annotate("", xy=(tx, ty), xytext=(bx, by),
                        arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.7))
        ax.set_title(
            "Bước 1: Biến đổi 2D FFT (Biên độ gốc |F|)\nTần số thấp nằm rời rạc ở 4 góc ảnh",
            fontsize=title_fs, fontweight="bold", color="#9A3412", pad=8
        )

    elif step_idx == 2:
        vmax_lin = float(np.percentile(mag_shifted, 99.85))
        im = ax.imshow(np.clip(mag_shifted, 0, vmax_lin), cmap="inferno", vmin=0.0, vmax=vmax_lin)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        ax.annotate(
            "Tâm (112, 112)",
            xy=(112, 112), xytext=(132, 34),
            fontsize=badge_fs, fontweight="bold", color="#FFFFFF",
            arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.8),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#9A3412", edgecolor="#FDE047", alpha=0.92)
        )
        ax.set_title(
            "Bước 2: Dịch tâm phổ (fftshift)\nGom tần số thấp về đúng tâm (112, 112)",
            fontsize=title_fs, fontweight="bold", color="#B45309", pad=8
        )

    elif step_idx == 3:
        im = ax.imshow(log_mag_with_dc, cmap="inferno", vmin=0.0, vmax=float(log_mag_with_dc.max()))
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        ax.annotate(
            f"Điểm tâm DC = {fmt(dc_val_before)}\n(độ sáng trung bình ảnh)",
            xy=(112, 112), xytext=(106, 26),
            ha="center", fontsize=badge_fs, fontweight="bold", color="#FFFFFF",
            arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=1.8),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0369A1", edgecolor="#7DD3FC", alpha=0.92)
        )
        ax.set_title(
            "Bước 3: Nén biên độ logarit log(1 + |F|)\nHiện rõ cấu trúc tần số cao ở ngoài biên",
            fontsize=title_fs, fontweight="bold", color="#0369A1", pad=8
        )

    elif step_idx == 4:
        im = ax.imshow(log_mag_no_dc, cmap="inferno", vmin=0.0, vmax=float(log_mag_with_dc.max()))
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        # Zoom nhỏ quanh tâm (112, 112) để thấy ô chính tâm đã về 0,00 (đen)
        axins = inset_axes(ax, width="30%", height="30%", loc="upper right", borderpad=0.9)
        axins.imshow(log_mag_no_dc[104:121, 104:121], cmap="inferno", vmin=0.0, vmax=float(log_mag_with_dc.max()))
        axins.set_xticks([])
        axins.set_yticks([])
        style_border(axins, "#6EE7B7", 1.8)
        axins.set_title("Phóng to tâm", fontsize=7.2, fontweight="bold", color="#FFFFFF",
                        pad=2, bbox=dict(boxstyle="round,pad=0.12", facecolor="#065F46", edgecolor="none"))

        ax.annotate(
            "Tâm (112, 112) = 0,00\n(đã khử DC)",
            xy=(112, 112), xytext=(62, 34),
            ha="center", fontsize=badge_fs, fontweight="bold", color="#FFFFFF",
            arrowprops=dict(arrowstyle="->", color="#6EE7B7", lw=1.8),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#047857", edgecolor="#6EE7B7", alpha=0.92)
        )
        ax.set_title(
            "Bước 4: Loại bỏ thành phần DC (DC removal)\nXóa độ sáng trung bình tại tâm (112, 112)",
            fontsize=title_fs, fontweight="bold", color="#047857", pad=8
        )

    elif step_idx == 5:
        im = ax.imshow(spec_zscore, cmap="coolwarm", vmin=-3.0, vmax=3.0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=cbar_pad)
        cb.ax.tick_params(labelsize=8)
        ax.text(
            112, 204,
            "Đỏ (>0): mạnh hơn TB ảnh | Xanh (<0): yếu hơn TB ảnh",
            ha="center", va="center", fontsize=badge_fs - 0.3, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#1E1B4B", edgecolor="#C7D2FE", alpha=0.9)
        )
        ax.set_title(
            "Bước 5: Chuẩn hóa Instance Z-score\nSẵn sàng nạp vào mạng FFT CNN",
            fontsize=title_fs, fontweight="bold", color="#3730A3", pad=8
        )

    ax.set_xticks([])
    ax.set_yticks([])
    style_border(ax, "#CBD5E1", 1.2)


# 3. Vẽ ảnh tổng hợp 2x3 (dễ chèn thẳng vào Word)
fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.8), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
fig.suptitle(
    "Minh họa 5 bước chuyển đổi từ 1 kênh ảnh (224×224) sang ảnh phổ biên độ chuẩn hóa cho nhánh FFT CNN",
    fontsize=14.2, fontweight="bold", color="#0F172A", y=0.975
)

for idx, ax in enumerate(axes.ravel()):
    draw_panel(ax, fig, idx, standalone=False)

plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.935], w_pad=2.0, h_pad=2.4)
plt.savefig(OUT_OVERVIEW, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved overview:", OUT_OVERVIEW)

# 4. Xuất 6 ảnh riêng lẻ cho từng bước
step_files = [
    (0, "step0_input_channel.png"),
    (1, "step1_fft2_raw.png"),
    (2, "step2_fftshift.png"),
    (3, "step3_log_magnitude.png"),
    (4, "step4_dc_removal.png"),
    (5, "step5_instance_zscore.png"),
]

for idx, fname in step_files:
    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    draw_panel(ax, fig, idx, standalone=True)
    plt.tight_layout()
    out_p = os.path.join(STEPS_DIR, fname)
    plt.savefig(out_p, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved step:", out_p)

