# -*- coding: utf-8 -*-
"""
Vẽ sơ đồ kiến trúc tổng thể hệ thống chữ Y cho phần mở đầu Mục 2.2 (Chương 2).
Thứ tự 3 nhánh khớp 100% với mục lục Word:
  2.2.1 EfficientNet-B0 (Spatial) -> 2.2.2 FFT CNN (Spectral) -> 2.2.3 CLIP ViT-B/16 (Semantic)
  -> 2.2.4 Feature Caching + FusionMLP / Adaptive Gated Fusion + Calibration (T*, tau*).
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

out_dir = r"D:\nam_4\DATN\figures"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "architecture_overview.png")

fig, ax = plt.subplots(figsize=(16.5, 7.6), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_xlim(0, 20.5)
ax.set_ylim(0.2, 9.3)
ax.axis("off")


def draw_box(x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155",
             title_color="#0F172A", sub_color="#334155", title_size=10.2, sub_size=8.6,
             lw=1.6, ls="-", radius=0.18, zorder=3, title_y_frac=0.19, sub_y_frac=-0.18):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(box)
    cx, cy = x + w / 2.0, y + h / 2.0
    if subtitle:
        ax.text(cx, cy + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(cx, cy + h * sub_y_frac, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, linespacing=1.28, zorder=zorder + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)


def draw_arrow(x1, y1, x2, y2, color="#475569", lw=1.6, zorder=2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                        color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=zorder
    )


def draw_line(x1, y1, x2, y2, color="#475569", lw=1.6, zorder=2):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", zorder=zorder)


# ==============================================================================
# TIÊU ĐỀ CHÍNH
# ==============================================================================
ax.text(10.25, 8.95, "Sơ đồ kiến trúc tổng thể hệ thống phân loại ảnh AI đa nhánh",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0F172A")
ax.text(10.25, 8.53, "Tiền xử lý chung (Dual-View) → Ba nhánh trích xuất đặc trưng độc lập → Lưu đệm đặc trưng → Hợp nhất thích ứng & Hiệu chuẩn",
        ha="center", va="center", fontsize=9.8, color="#475569")

# ==============================================================================
# KHUNG PHÂN NHÓM MỜ (GIAI ĐOẠN TRÍCH XUẤT 3 NHÁNH & MỤC 2.2.4 HỢP NHẤT)
# ==============================================================================
group_branches = FancyBboxPatch(
    (5.65, 0.72), 6.20, 7.35,
    boxstyle="round,pad=0.05,rounding_size=0.22",
    facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--", zorder=1
)
ax.add_patch(group_branches)
ax.text(8.75, 7.82, "Ba nhánh trích xuất đặc trưng độc lập (2.2.1 – 2.2.3)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#334155", zorder=2)

group_fusion = FancyBboxPatch(
    (12.40, 0.72), 7.80, 7.35,
    boxstyle="round,pad=0.05,rounding_size=0.22",
    facecolor="#F0F9FF", edgecolor="#BAE6FD", linewidth=1.2, linestyle="--", zorder=1
)
ax.add_patch(group_fusion)
ax.text(16.30, 7.82, "Hợp nhất đa phương thức MLP & Hiệu chuẩn (2.2.4)",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0369A1", zorder=2)

# ==============================================================================
# CỘT 1: ẢNH ĐẦU VÀO
# ==============================================================================
draw_box(0.25, 3.65, 2.05, 1.50,
         "Ảnh đầu vào\nRGB", "(W × H × 3)",
         fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A", title_size=10.2, sub_size=8.8)

# ==============================================================================
# CỘT 2: TIỀN XỬ LÝ CHUNG (CommonProcess)
# ==============================================================================
draw_box(2.85, 3.30, 2.25, 2.20,
         "Tiền xử lý chung\n(CommonProcess)",
         "• Chuẩn hóa EXIF / Alpha\n• Lật ngang đồng bộ\n• Tách 2 góc nhìn\n  (view_native & view_global)",
         fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A", title_size=9.8, sub_size=8.1)

draw_arrow(2.35, 4.40, 2.80, 4.40, color="#1D4ED8")

# ==============================================================================
# CỘT 3: 3 NHÁNH ĐỘC LẬP (2.2.1 -> 2.2.2 -> 2.2.3)
# ==============================================================================
# Nhánh 1 (Trên): EfficientNet-B0 (2.2.1)
y1 = 5.72
draw_box(5.82, y1, 2.58, 1.68,
         "view_native (224×224)",
         "• GĐ 1: Ảnh sạch + ImageNet Norm\n• GĐ 2: + Nén JPEG / Blur / Jitter\n• Đầu vào: Tensor (3, 224, 224)",
         fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_size=9.2, sub_size=7.9,
         title_y_frac=0.31, sub_y_frac=-0.11)
draw_box(8.82, y1, 2.78, 1.68,
         "2.2.1. EfficientNet-B0",
         "Đặc trưng điểm ảnh cục bộ\nVector đầu ra: 1.280-D",
         fc="#FFEDD5", ec="#C2410C", title_color="#7C2D12", title_size=9.8, sub_size=8.4)
draw_arrow(8.45, y1 + 0.84, 8.77, y1 + 0.84, color="#C2410C")

# Nhánh 2 (Giữa): FFT CNN (2.2.2)
y2 = 3.56
draw_box(5.82, y2, 2.58, 1.68,
         "view_native (224×224)",
         "• GĐ 1: 2D FFT 1 kênh Y' (sạch)\n• GĐ 2: 4 kênh YCbCr + Hann + Aug\n• Khử DC + Log1p + Z-score",
         fc="#ECFDF5", ec="#059669", title_color="#065F46", title_size=9.2, sub_size=7.9,
         title_y_frac=0.31, sub_y_frac=-0.11)
draw_box(8.82, y2, 2.78, 1.68,
         "2.2.2. FFT CNN",
         "Residual Spectral CNN\nVector đầu ra: 256-D",
         fc="#D1FAE5", ec="#047857", title_color="#064E3B", title_size=9.8, sub_size=8.4)
draw_arrow(8.45, y2 + 0.84, 8.77, y2 + 0.84, color="#047857")

# Nhánh 3 (Dưới): CLIP ViT-B/16 (2.2.3)
y3 = 1.40
draw_box(5.82, y3, 2.58, 1.68,
         "view_global (W×H)",
         "• Resize cạnh ngắn 224 (Bicubic)\n• Cắt tâm 224×224 + CLIP Norm\n• Cố định qua cả 2 giai đoạn",
         fc="#F5F3FF", ec="#7C3AED", title_color="#5B21B6", title_size=9.2, sub_size=7.9,
         title_y_frac=0.31, sub_y_frac=-0.11)
draw_box(8.82, y3, 2.78, 1.68,
         "2.2.3. CLIP ViT-B/16",
         "Đóng băng 100% backbone\nVector: 512-D (L2-Norm)",
         fc="#EDE9FE", ec="#6D28D9", title_color="#4C1D95", title_size=9.8, sub_size=8.4)
draw_arrow(8.45, y3 + 0.84, 8.77, y3 + 0.84, color="#6D28D9")

# Bus rẽ nhánh chữ Y từ CommonProcess -> 3 nhánh
bx_left = 5.42
draw_line(5.15, 4.40, bx_left, 4.40, color="#334155")
draw_line(bx_left, y3 + 0.84, bx_left, y1 + 0.84, color="#334155")
draw_arrow(bx_left, y1 + 0.84, 5.77, y1 + 0.84, color="#EA580C")
draw_arrow(bx_left, y2 + 0.84, 5.77, y2 + 0.84, color="#059669")
draw_arrow(bx_left, y3 + 0.84, 5.77, y3 + 0.84, color="#7C3AED")

# ==============================================================================
# CỘT 4: FEATURE CACHING -> ADAPTIVE GATED FUSION -> MLP -> CALIBRATION
# ==============================================================================
# Feature Caching
draw_box(12.65, 3.45, 2.10, 1.90,
         "Feature Caching\n(Nối 2.048-D)",
         "1.280 + 256 + 512\nĐồng bộ mẫu &\nhai góc nhìn lật",
         fc="#FFFFFF", ec="#475569", title_color="#0F172A", title_size=9.6, sub_size=8.2)

# Bus hội tụ từ 3 nhánh -> Feature Caching
bx_right = 12.15
draw_line(11.65, y1 + 0.84, bx_right, y1 + 0.84, color="#C2410C")
draw_line(11.65, y2 + 0.84, bx_right, y2 + 0.84, color="#047857")
draw_line(11.65, y3 + 0.84, bx_right, y3 + 0.84, color="#6D28D9")
draw_line(bx_right, y3 + 0.84, bx_right, y1 + 0.84, color="#334155")
draw_arrow(bx_right, 4.40, 12.60, 4.40, color="#334155")

# Chuẩn hóa & GateNet (trên) + Thân MLP (dưới)
draw_box(15.25, 4.95, 2.40, 1.95,
         "Chuẩn hóa & GateNet",
         "• LayerNorm từng nhánh\n• Cân bằng năng lượng α\n• Cổng thích ứng g(x)\n  (GateFloor = 0.35)",
         fc="#E0F2FE", ec="#0284C7", title_color="#0C4A6E", title_size=9.5, sub_size=8.1)

draw_box(15.25, 1.85, 2.40, 1.95,
         "Thân phân loại MLP",
         "2.048 → 512 → 128 → 1\n• Kích hoạt GELU\n• Dropout (0.3 / 0.2)\n• Xuất điểm Logit thô",
         fc="#DBEAFE", ec="#1D4ED8", title_color="#1E3A8A", title_size=9.5, sub_size=8.1)

# Mũi tên Feature Caching -> GateNet -> MLP
draw_line(14.80, 4.40, 15.02, 4.40, color="#0284C7")
draw_line(15.02, 4.40, 15.02, 5.92, color="#0284C7")
draw_arrow(15.02, 5.92, 15.20, 5.92, color="#0284C7")
draw_arrow(16.45, 4.90, 16.45, 3.86, color="#1D4ED8")

# Hiệu chuẩn hậu nghiệm & Đầu ra P(AI)
draw_box(18.15, 3.40, 1.85, 2.00,
         "Hiệu chuẩn\n(T*, τ*)",
         "Temperature Scaling\n& Logit Shift\n→ Xác suất P(AI)\n(Real / AI)",
         fc="#FEF2F2", ec="#DC2626", title_color="#991B1B", title_size=9.6, sub_size=8.1)

# Mũi tên MLP -> Hiệu chuẩn
draw_line(17.70, 2.82, 17.92, 2.82, color="#DC2626")
draw_line(17.92, 2.82, 17.92, 4.40, color="#DC2626")
draw_arrow(17.92, 4.40, 18.10, 4.40, color="#DC2626")

# Ghi chú chân sơ đồ
ax.text(10.25, 0.38,
        "Lưu ý: GĐ 1 = Đợt huấn luyện nền (ảnh sạch, FFT 1 kênh); GĐ 2 = Đợt nâng cấp (Aug = JPEG/Blur/Resize-Jitter, FFT 4 kênh + Hann + Radial, GateFloor = 0.35).",
        ha="center", va="center", fontsize=8.6, style="italic", color="#475569")

plt.tight_layout(pad=0.3)
plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
plt.close(fig)
print("Saved:", out_path)

