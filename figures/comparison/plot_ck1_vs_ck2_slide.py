import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

root = Path(__file__).resolve().parents[2]
out_dir = Path(__file__).resolve().parent
out_dir.mkdir(parents=True, exist_ok=True)

c1_clean = json.loads((root / "code/system/checkpoints/stage2/evaluation/clean_test.json").read_text(encoding="utf-8"))
c2_clean = json.loads((root / "code/system/checkpoints_2/stage2/evaluation/clean_test.json").read_text(encoding="utf-8"))
c1_jpeg = json.loads((root / "code/system/checkpoints/stage2/evaluation/jpeg_robustness.json").read_text(encoding="utf-8"))
c2_jpeg = json.loads((root / "code/system/checkpoints_2/stage2/evaluation/jpeg_robustness.json").read_text(encoding="utf-8"))

# ==============================================================================
# BIỂU ĐỒ 1: Dashboard 2 khung (Trái: Độ bao phủ Recall | Phải: Chống nén JPEG)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=300)
fig.patch.set_facecolor("white")

models = [
    ("spatial_branch_head", "EfficientNet-B0"),
    ("ablation_spatial_spectral", "EffNet + FFT"),
    ("ablation_spatial_semantic", "EffNet + CLIP"),
    ("fusion_baseline", "Fusion MLP"),
    ("ablation_semantic_spectral", "CLIP + FFT"),
    ("fusion_gated_calibrated", "Adaptive Gate"),
]

ck1_recalls = [c1_clean[k]["test_clean"]["overall"]["recall"] * 100 for k, _ in models]
ck2_recalls = [c2_clean[k]["test_clean"]["overall"]["recall"] * 100 for k, _ in models]
labels = [lbl for _, lbl in models]

x = np.arange(len(models))
width = 0.36

bars1 = ax1.bar(x - width / 2, ck1_recalls, width, label="Giai đoạn 1 (checkpoints)", color="#94a3b8", edgecolor="#64748b", linewidth=1.0)
bars2 = ax1.bar(x + width / 2, ck2_recalls, width, label="Giai đoạn 2 (checkpoints_2 - Cải tiến)", color="#2563eb", edgecolor="#1e40af", linewidth=1.0)
bars2[-1].set_facecolor("#ea580c")
bars2[-1].set_edgecolor("#9a3412")

ax1.set_title("A. Độ bao phủ ảnh AI (Test Recall %) trên 36,500 ảnh AI", fontsize=12.5, fontweight="bold", pad=14, color="#0f172a")
ax1.set_ylabel("Độ bao phủ ảnh AI - Recall (%)", fontsize=11, fontweight="bold", color="#1e293b")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9.8, fontweight="bold", color="#1e293b")
ax1.set_ylim(58, 101.5)
ax1.grid(axis="y", linestyle="--", alpha=0.45)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for b1, b2 in zip(bars1, bars2):
    v1 = b1.get_height()
    v2 = b2.get_height()
    diff = v2 - v1
    ax1.text(b1.get_x() + b1.get_width() / 2, v1 + 0.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#475569", fontweight="semibold")
    ax1.text(b2.get_x() + b2.get_width() / 2, v2 + 0.5, f"{v2:.1f}%\n(+{diff:.1f}%)", ha="center", va="bottom", fontsize=8.8, color="#c2410c" if b2 == bars2[-1] else "#1d4ed8", fontweight="bold")

ax1.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9.8)

# Khung Phải: Độ bền chống nén JPEG (Clean -> Q90 -> Q70 -> Q50 -> Q30)
qualities = ["Clean", "Q90", "Q70", "Q50", "Q30"]
q_keys = [None, "jpeg_90", "jpeg_70", "jpeg_50", "jpeg_30"]


def get_curve(c_clean, c_jpeg, m_key):
    vals = []
    for qk in q_keys:
        if qk is None:
            vals.append(c_clean[m_key]["test_clean"]["macro_avg_all"]["balanced_acc"] * 100)
        else:
            vals.append(c_jpeg["by_quality"][qk][m_key]["macro_avg_all"]["balanced_acc"] * 100)
    return vals


g1_gate = get_curve(c1_clean, c1_jpeg, "fusion_gated_calibrated")
g2_gate = get_curve(c2_clean, c2_jpeg, "fusion_gated_calibrated")
g1_mlp = get_curve(c1_clean, c1_jpeg, "fusion_baseline")
g2_mlp = get_curve(c2_clean, c2_jpeg, "fusion_baseline")
g1_spa = get_curve(c1_clean, c1_jpeg, "spatial_branch_head")
g2_spa = get_curve(c2_clean, c2_jpeg, "spatial_branch_head")

qx = np.arange(len(qualities))
ax2.plot(qx, g2_gate, marker="o", linewidth=2.8, markersize=7.5, color="#ea580c", label="Adaptive Gate (GĐ 2 - checkpoints_2)", zorder=5)
ax2.plot(qx, g1_gate, marker="o", linewidth=2.0, markersize=6, linestyle="--", color="#fdba74", label="Adaptive Gate (GĐ 1 - checkpoints)", zorder=4)

ax2.plot(qx, g2_mlp, marker="s", linewidth=2.4, markersize=6.5, color="#2563eb", label="Fusion MLP (GĐ 2 - checkpoints_2)", zorder=5)
ax2.plot(qx, g1_mlp, marker="s", linewidth=1.8, markersize=5.5, linestyle="--", color="#93c5fd", label="Fusion MLP (GĐ 1 - checkpoints)", zorder=3)

ax2.plot(qx, g2_spa, marker="^", linewidth=2.2, markersize=6.5, color="#16a34a", label="EfficientNet-B0 (GĐ 2 - checkpoints_2)", zorder=4)
ax2.plot(qx, g1_spa, marker="^", linewidth=1.8, markersize=5.5, linestyle="--", color="#86efac", label="EfficientNet-B0 (GĐ 1 - checkpoints)", zorder=2)

for i in range(len(qualities)):
    ax2.annotate(f"{g2_gate[i]:.1f}%", (qx[i], g2_gate[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color="#c2410c")

ax2.annotate(
    f"Adaptive Gate tại Q30:\n84.4% → 92.6% (+8.2%)",
    xy=(4, g2_gate[-1]),
    xytext=(2.55, 95.8),
    arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.3),
    fontsize=8.6,
    fontweight="bold",
    color="#9a3412",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#fdba74"),
)

ax2.annotate(
    f"Fusion MLP tại Q30:\n76.6% → 88.9% (+12.3%)",
    xy=(4, g2_mlp[-1]),
    xytext=(2.48, 80.5),
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
    fontsize=8.6,
    fontweight="bold",
    color="#1e40af",
    bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"),
)

ax2.annotate(
    f"EffNet-B0 tại Q30:\n71.5% → 84.3% (+12.9%)",
    xy=(4, g2_spa[-1]),
    xytext=(2.55, 72.3),
    arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3),
    fontsize=8.6,
    fontweight="bold",
    color="#15803d",
    bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#86efac"),
)

ax2.set_title("B. Độ bền chống nén ảnh JPEG (Balanced Accuracy %)", fontsize=12.5, fontweight="bold", pad=14, color="#0f172a")
ax2.set_ylabel("Test Balanced Accuracy (%)", fontsize=11, fontweight="bold", color="#1e293b")
ax2.set_xlabel("Mức chất lượng ảnh (Từ ảnh gốc Clean đến nén nặng Q30)", fontsize=10.5, fontweight="bold", color="#1e293b")
ax2.set_xticks(qx)
ax2.set_xticklabels(qualities, fontsize=10.5, fontweight="bold", color="#1e293b")
ax2.set_ylim(68, 99.5)
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6, ncol=1)

fig.suptitle("Tổng hợp Hiệu quả Cải tiến từ Giai đoạn 1 (checkpoints) sang Giai đoạn 2 (checkpoints_2)", fontsize=14.5, fontweight="bold", y=0.98, color="#0f172a")
plt.tight_layout(rect=[0, 0, 1, 0.94])

chart1_path = out_dir / "compare_ck1_vs_ck2_dashboard.png"
fig.savefig(chart1_path, dpi=300)
plt.close(fig)
print(f"Saved: {chart1_path}")

# ==============================================================================
# BIỂU ĐỒ 2: 6 Chỉ số Tăng trưởng cốt lõi của Adaptive Gate Fusion
# ==============================================================================
fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=300)
fig.patch.set_facecolor("white")

metrics_labels = [
    "Độ chính xác AI trong tập huấn luyện\n(Test Known Bal-ACC)",
    "Tổng độ bao phủ 5 bộ AI\n(Test Overall Recall)",
    "Độ chính xác AI không có trong tập huấn luyện\n(Test Unseen Bal-ACC)",
    "Độ bền khi nén nặng JPEG Q50\n(Test Overall Bal-ACC)",
    "Độ bao phủ AI mới (SD3 & MJv6)\n(Test Unseen Recall)",
    "Độ bao phủ riêng Midjourney V6\n(Unseen MJv6 Recall)",
]

v_ck1 = [
    c1_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_known"]["balanced_acc"] * 100,
    c1_clean["fusion_gated_calibrated"]["test_clean"]["overall"]["recall"] * 100,
    c1_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_unseen"]["balanced_acc"] * 100,
    c1_jpeg["by_quality"]["jpeg_50"]["fusion_gated_calibrated"]["macro_avg_all"]["balanced_acc"] * 100,
    c1_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_unseen"]["recall"] * 100,
    c1_clean["fusion_gated_calibrated"]["test_clean"]["per_generator"]["Midjourney_V6"]["recall"] * 100,
]

v_ck2 = [
    c2_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_known"]["balanced_acc"] * 100,
    c2_clean["fusion_gated_calibrated"]["test_clean"]["overall"]["recall"] * 100,
    c2_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_unseen"]["balanced_acc"] * 100,
    c2_jpeg["by_quality"]["jpeg_50"]["fusion_gated_calibrated"]["macro_avg_all"]["balanced_acc"] * 100,
    c2_clean["fusion_gated_calibrated"]["test_clean"]["macro_avg_unseen"]["recall"] * 100,
    c2_clean["fusion_gated_calibrated"]["test_clean"]["per_generator"]["Midjourney_V6"]["recall"] * 100,
]

y = np.arange(len(metrics_labels))
h = 0.36

b1 = ax.barh(y - h / 2, v_ck1, h, label="Giai đoạn 1 (checkpoints)", color="#cbd5e1", edgecolor="#64748b")
b2 = ax.barh(y + h / 2, v_ck2, h, label="Giai đoạn 2 (checkpoints_2 - Đề xuất)", color="#2563eb", edgecolor="#1e3a8a")

ax.set_yticks(y)
ax.set_yticklabels(metrics_labels, fontsize=10.5, fontweight="bold", color="#0f172a")
ax.invert_yaxis()
ax.set_xlim(70, 105.5)
ax.set_xlabel("Tỷ lệ phần trăm (%)", fontsize=11, fontweight="bold", color="#1e293b")
ax.set_title(
    "Adaptive Gate Fusion: Các Chỉ số Tăng trưởng từ Giai đoạn 1 → Giai đoạn 2\n(Đánh giá trên 43,800 ảnh Tập Test | Giữ nguyên tỷ lệ báo nhầm ảnh thật FPR ≈ 2.0%)",
    fontsize=13,
    fontweight="bold",
    pad=36,
    color="#0f172a",
)
ax.grid(axis="x", linestyle="--", alpha=0.45)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for bar1, bar2 in zip(b1, b2):
    val1 = bar1.get_width()
    val2 = bar2.get_width()
    delta = val2 - val1
    ax.text(val1 + 0.35, bar1.get_y() + bar1.get_height() / 2, f"{val1:.2f}%", va="center", ha="left", fontsize=9.3, color="#475569", fontweight="semibold")
    ax.text(val2 + 0.35, bar2.get_y() + bar2.get_height() / 2, f"{val2:.2f}%  (+{delta:.2f}%)", va="center", ha="left", fontsize=9.8, color="#1d4ed8", fontweight="bold")

ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.095), ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=10.2)

plt.tight_layout(rect=[0, 0.06, 1, 0.98])

chart2_path = out_dir / "compare_ck1_vs_ck2_key_gains.png"
fig.savefig(chart2_path, dpi=300)
plt.close(fig)
print(f"Saved: {chart2_path}")

