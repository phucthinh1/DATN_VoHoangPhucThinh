# -*- coding: utf-8 -*-
"""
Tạo ảnh minh họa trực quan 1 cặp Ảnh thật (MS_COCO) và Ảnh AI cùng nhóm (group_id)
để người xem nhìn vào thấy ngay nhánh FFT CNN phát hiện được những dấu vết gì trên miền tần số:
  - Cột 1: Ảnh gốc RGB view_native (224x224) — mắt thường rất khó phân biệt.
  - Cột 2: Kênh chi tiết nhiễu mịn (Y' - Gaussian Blur) — ảnh thật có hạt nhiễu cảm biến đều, ảnh AI quá mịn.
  - Cột 3: Phổ 2D FFT (đã nhân cửa sổ 2D Hann, cùng thang màu) — ảnh thật giữ năng lượng tần số cao ở vùng biên, ảnh AI tối sẫm ở biên.
  - Cột 4: Đồ thị đường cong năng lượng theo 64 vòng tròn đồng tâm (Real vs. AI) — tách biệt rõ rệt ở vùng tần số trung và cao.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, r"D:\nam_4\DATN\code\pre_processing\pre_processing_all_and_branchs")
sys.path.insert(0, r"D:\nam_4\DATN\code\system\branch")
from pre_processing_FFT import FFTPreprocessor
from FFT import _build_radial_bins

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

DATA_ROOT = r"D:\nam_4\DATN\dataset\Defactify_dataset"
OUT_PATH = r"D:\nam_4\DATN\figures\fft\fft_real_vs_ai_same_group.png"

prep_unnorm = FFTPreprocessor(mode="ycbcr_residual", use_hann=True, remove_dc=True, normalize=False)
bin_idx, bin_counts = _build_radial_bins(224, 224, 64)


def center_crop_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    left = max(0, (w - 224) // 2)
    top = max(0, (h - 224) // 2)
    return img.crop((left, top, left + 224, top + 224))


def radial_64(spec_2d: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(spec_2d).float().view(1, 1, -1)
    s = torch.zeros((1, 1, 64), dtype=torch.float32)
    s.scatter_add_(2, bin_idx.view(1, 1, -1), t)
    return (s / bin_counts.view(1, 1, -1))[0, 0].numpy()


def compute_features(img_path: str):
    with Image.open(img_path) as im:
        if im.width < 224 or im.height < 224:
            return None
        crop = center_crop_224(im.convert("RGB"))
    rgb = np.asarray(crop, dtype=np.float32) / 255.0
    # Tách Y' và phần dư (Y' - Gaussian Blur) trước Hann để hiển thị rõ chi tiết bề mặt
    y_p, _, _ = prep_unnorm._rgb_pil_to_ycbcr(crop)
    x4d = y_p.view(1, 1, 224, 224)
    padded = torch.nn.functional.pad(x4d, (1, 1, 1, 1), mode="reflect")
    smoothed = torch.nn.functional.conv2d(padded, prep_unnorm._gauss_kernel).view(224, 224)
    residual_vis = (y_p - smoothed).numpy()  # (224, 224), quanh 0

    # Phổ 2D FFT có 2D Hann, khử DC, CHƯA Z-score để so sánh tuyệt đối năng lượng tần số cao giữa Real và AI
    spec_4 = prep_unnorm(crop).numpy()  # (4, 224, 224)
    spec_y = spec_4[0]
    rad_y = radial_64(spec_y)
    return rgb, residual_vis, spec_y, rad_y


# 1. Quét tìm cặp (MS_COCO, SDXL) cùng group_id trong tập validation thể hiện rõ nhất:
#    - Ảnh thật & ảnh AI đều sắc nét, màu sắc đẹp (không phải ảnh đen trắng/trơn)
#    - Chênh lệch năng lượng tần số cao (vòng 35..63) rõ rệt và nhất quán (Real > AI)
df = pd.read_csv(os.path.join(DATA_ROOT, "metadata.csv"))
val_df = df[df["split"] == "validation"]
groups = val_df["group_id"].unique()[:200]

best_pair = None
best_score = -1.0

for gid in groups:
    sub = val_df[val_df["group_id"] == gid]
    r_rows = sub[sub["model_name"] == "MS_COCO"]
    a_rows = sub[sub["model_name"] == "Stable_Diffusion_XL"]
    if len(r_rows) == 0 or len(a_rows) == 0:
        continue
    r_path = os.path.join(DATA_ROOT, r_rows.iloc[0]["filepath"])
    a_path = os.path.join(DATA_ROOT, a_rows.iloc[0]["filepath"])
    if not (os.path.exists(r_path) and os.path.exists(a_path)):
        continue
    r_feat = compute_features(r_path)
    a_feat = compute_features(a_path)
    if r_feat is None or a_feat is None:
        continue
    r_rgb, r_res, r_spec, r_rad = r_feat
    a_rgb, a_res, a_spec, a_rad = a_feat
    # Đảm bảo ảnh có màu sắc rõ (không phải ảnh đen trắng)
    r_sat = float(np.mean(np.max(r_rgb, axis=-1) - np.min(r_rgb, axis=-1)))
    a_sat = float(np.mean(np.max(a_rgb, axis=-1) - np.min(a_rgb, axis=-1)))
    if r_sat < 0.12 or a_sat < 0.12:
        continue
    # Chênh lệch trung bình năng lượng ở vùng tần số cao (vòng 35..63) nhưng tương đương ở tần số thấp (vòng 2..12)
    hf_gap = float(np.mean(r_rad[35:] - a_rad[35:]))
    lf_diff = float(np.abs(np.mean(r_rad[2:12] - a_rad[2:12])))
    # Yêu cầu đường Real nằm trên đường AI liên tục ở vùng tần số cao
    if np.min(r_rad[30:] - a_rad[30:]) < 0.15:
        continue
    score = hf_gap - 0.5 * lf_diff
    if score > best_score:
        best_score = score
        best_pair = (gid, r_rows.iloc[0]["filepath"], a_rows.iloc[0]["filepath"], r_feat, a_feat)

gid, r_fp, a_fp, (r_rgb, r_res, r_spec, r_rad), (a_rgb, a_res, a_spec, a_rad) = best_pair
print(f"Selected group_id={gid}, score={best_score:.3f}")
print(f"  Real: {r_fp} | HF mean(35..63)={r_rad[35:].mean():.3f}")
print(f"  AI  : {a_fp} | HF mean(35..63)={a_rad[35:].mean():.3f}")

# Thang hiển thị chung để so sánh công bằng 1-1 giữa Ảnh thật và Ảnh AI
res_lim = float(np.percentile(np.abs(np.concatenate([r_res.ravel(), a_res.ravel()])), 98.5))
spec_vmax = float(np.percentile(np.concatenate([r_spec.ravel(), a_spec.ravel()]), 99.6))

# 2. Vẽ figure 2 hàng x 4 cột (cột 4 gộp 2 hàng cho đồ thị 64 vòng đồng tâm)
fig = plt.figure(figsize=(17.2, 8.6), dpi=300, facecolor="#FFFFFF")
gs = GridSpec(2, 4, figure=fig, width_ratios=[1.0, 1.0, 1.08, 1.55], wspace=0.22, hspace=0.26)

fig.suptitle(
    f"Minh họa trực quan dấu vết nhánh FFT CNN phát hiện: Ảnh thật (MS_COCO) và Ảnh AI (SDXL) cùng nhóm ({gid})",
    fontsize=14.2, fontweight="bold", color="#0F172A", y=0.97
)

# --- HÀNG 1: ẢNH THẬT (MS_COCO) ---
ax_r1 = fig.add_subplot(gs[0, 0])
ax_r1.imshow(r_rgb)
ax_r1.set_title("1. Ảnh gốc view_native (224×224)\nẢnh thật (MS_COCO)", fontsize=10.2, fontweight="bold", color="#065F46", pad=7)
ax_r1.set_ylabel("ẢNH THẬT\n(MS_COCO)", fontsize=11.5, fontweight="bold", color="#047857", labelpad=10)

ax_r2 = fig.add_subplot(gs[0, 1])
ax_r2.imshow(r_res, cmap="gray", vmin=-res_lim, vmax=res_lim)
ax_r2.set_title("2. Kênh nhiễu mịn (Y' − Blur)\nNhiều hạt nhiễu cảm biến tự nhiên", fontsize=10.2, fontweight="bold", color="#065F46", pad=7)

ax_r3 = fig.add_subplot(gs[0, 2])
im_r3 = ax_r3.imshow(r_spec, cmap="inferno", vmin=0.0, vmax=spec_vmax)
ax_r3.set_title("3. Phổ 2D FFT (có 2D Hann)\nVùng biên tần số cao còn sáng rõ", fontsize=10.2, fontweight="bold", color="#065F46", pad=7)
cb1 = fig.colorbar(im_r3, ax=ax_r3, fraction=0.046, pad=0.03)
cb1.ax.tick_params(labelsize=8)

# --- HÀNG 2: ẢNH AI (SDXL) ---
ax_a1 = fig.add_subplot(gs[1, 0])
ax_a1.imshow(a_rgb)
ax_a1.set_title("Ảnh AI (Stable Diffusion XL)\nMắt thường rất khó phân biệt thật/AI", fontsize=10.2, fontweight="bold", color="#991B1B", pad=7)
ax_a1.set_ylabel("ẢNH AI\n(SDXL)", fontsize=11.5, fontweight="bold", color="#B91C1C", labelpad=10)

ax_a2 = fig.add_subplot(gs[1, 1])
ax_a2.imshow(a_res, cmap="gray", vmin=-res_lim, vmax=res_lim)
ax_a2.set_title("Kênh nhiễu mịn (Y' − Blur)\nBề mặt trơn mịn, thiếu hạt nhiễu vi mô", fontsize=10.2, fontweight="bold", color="#991B1B", pad=7)

ax_a3 = fig.add_subplot(gs[1, 2])
im_a3 = ax_a3.imshow(a_spec, cmap="inferno", vmin=0.0, vmax=spec_vmax)
ax_a3.set_title("Phổ 2D FFT (cùng thang màu)\nVùng biên tần số cao tối sẫm rõ rệt", fontsize=10.2, fontweight="bold", color="#991B1B", pad=7)
cb2 = fig.colorbar(im_a3, ax=ax_a3, fraction=0.046, pad=0.03)
cb2.ax.tick_params(labelsize=8)

for a, col in [(ax_r1, "#10B981"), (ax_r2, "#10B981"), (ax_r3, "#10B981"),
               (ax_a1, "#EF4444"), (ax_a2, "#EF4444"), (ax_a3, "#EF4444")]:
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_edgecolor(col)
        s.set_linewidth(1.8)

# --- CỘT 4 (GỘP 2 HÀNG): ĐỒ THỊ ĐƯỜNG CONG 64 VÒNG TRÒN ĐỒNG TÂM ---
ax_rad = fig.add_subplot(gs[:, 3])
rings = np.arange(1, 65)
ax_rad.plot(rings, r_rad, color="#059669", linewidth=2.6, marker="o", markersize=3.2, markevery=3, label="Ảnh thật (MS_COCO)")
ax_rad.plot(rings, a_rad, color="#DC2626", linewidth=2.6, marker="s", markersize=3.2, markevery=3, label="Ảnh AI (SDXL)")

# Tô bóng vùng chênh lệch tần số cao (vòng 28..64)
ax_rad.fill_between(rings[27:], a_rad[27:], r_rad[27:], color="#FCA5A5", alpha=0.40, label="Khoảng hụt năng lượng tần số cao của ảnh AI")
ax_rad.axvline(28, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.8)

ax_rad.text(14, max(r_rad.max(), a_rad.max()) * 0.96, "Tần số thấp\n(hình khối chung)", ha="center", va="top",
            fontsize=8.6, color="#334155", bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1"))
ax_rad.text(46, max(r_rad.max(), a_rad.max()) * 0.96, "Vùng tần số trung – cao\n(nhiễu hạt & chi tiết mịn)", ha="center", va="top",
            fontsize=8.6, fontweight="bold", color="#991B1B", bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5"))

mid_x = 48
mid_y = 0.5 * (r_rad[mid_x - 1] + a_rad[mid_x - 1])
ax_rad.annotate(
    f"Ảnh AI tụt năng lượng mạnh\n(Real TB = {r_rad[34:].mean():.2f} vs AI TB = {a_rad[34:].mean():.2f})".replace(".", ","),
    xy=(mid_x, mid_y), xytext=(36, mid_y + 1.45),
    ha="center", fontsize=8.9, fontweight="bold", color="#991B1B",
    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.7),
    bbox=dict(boxstyle="round,pad=0.28", fc="#FEE2E2", ec="#F87171")
)

ax_rad.set_title("4. So sánh đường cong năng lượng\ntheo 64 vòng tròn đồng tâm", fontsize=10.8, fontweight="bold", color="#0F172A", pad=9)
ax_rad.set_xlabel("Chỉ số vòng đồng tâm tính từ tâm ra mép (1 → 64)", fontsize=9.8, fontweight="bold")
ax_rad.set_ylabel("Biên độ phổ logarit trung bình log(1 + |F|)", fontsize=9.8, fontweight="bold")
ax_rad.set_xlim(1, 64)
ax_rad.set_ylim(0.0, max(r_rad.max(), a_rad.max()) * 1.05)
ax_rad.grid(True, linestyle="--", alpha=0.35)
ax_rad.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.95)
for s in ax_rad.spines.values():
    s.set_edgecolor("#94A3B8")
    s.set_linewidth(1.2)

plt.subplots_adjust(left=0.055, right=0.985, top=0.875, bottom=0.08)
plt.savefig(OUT_PATH, dpi=300, facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", OUT_PATH)
