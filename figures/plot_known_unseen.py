# -*- coding: utf-8 -*-
"""
Vẽ 2 biểu đồ phân bố số lượng ảnh cho nhóm Known và nhóm Unseen
từ dữ liệu sạch metadata.csv (94,272 ảnh).
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Đọc trực tiếp từ metadata.csv sạch (94,272 ảnh)
df = pd.read_csv(r"D:\nam_4\DATN\dataset\Defactify_dataset\metadata.csv")
pivot = pd.crosstab(df["split"], df["model_name"])

out_dir = r"D:\nam_4\DATN\figures"
os.makedirs(out_dir, exist_ok=True)

# Font hỗ trợ tiếng Việt tốt trên Windows
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# Màu đồng bộ với biểu đồ sau làm sạch (chart_models_sau_xoa.png)
C_TRAIN = "#fc4103"
C_VAL   = "#c700b3"
C_TEST  = "#238704"

# ==============================================================================
# BIỂU ĐỒ 1: NHÓM KNOWN (MS_COCO + 3 BỘ SINH AI ĐÃ BIẾT)
# ==============================================================================
known_models = ["MS_COCO", "DALL-E_3", "Stable_Diffusion_2.1", "Stable_Diffusion_XL"]
known_labels = ["MS_COCO\n(Ảnh thật - Real)", "DALL-E 3\n(AI Known)", "SD 2.1\n(AI Known)", "SDXL\n(AI Known)"]

tr_k = [int(pivot.loc["train", m]) for m in known_models]
va_k = [int(pivot.loc["validation", m]) for m in known_models]
te_k = [int(pivot.loc["test", m]) for m in known_models]
tot_k = [tr_k[i] + va_k[i] + te_k[i] for i in range(len(known_models))]
sum_known = sum(tot_k)

x1 = np.arange(len(known_models))
w1 = 0.24

fig1, ax1 = plt.subplots(figsize=(12.5, 6.6), dpi=300)
fig1.patch.set_facecolor("#FFFFFF")
ax1.set_facecolor("#F8FAFC")

ax1.bar(x1 - w1, tr_k, w1, label=f"Tập Train ({tr_k[0]:,} ảnh/model)", color=C_TRAIN, edgecolor=C_TRAIN, linewidth=1, zorder=3)
ax1.bar(x1,      va_k, w1, label=f"Tập Validation ({va_k[0]:,} ảnh/model)", color=C_VAL, edgecolor=C_VAL, linewidth=1, zorder=3)
ax1.bar(x1 + w1, te_k, w1, label=f"Tập Test ({te_k[0]:,} ảnh/model)", color=C_TEST, edgecolor=C_TEST, linewidth=1, zorder=3)

for i in range(len(known_models)):
    ax1.annotate(f"{tr_k[i]:,}", xy=(x1[i] - w1, tr_k[i]), xytext=(0, 4), textcoords="offset points",
                 ha="center", va="bottom", fontsize=11, fontweight="bold", color="#C2410C")
    ax1.annotate(f"{va_k[i]:,}", xy=(x1[i], va_k[i]), xytext=(0, 4), textcoords="offset points",
                 ha="center", va="bottom", fontsize=11, fontweight="bold", color="#9D174D")
    ax1.annotate(f"{te_k[i]:,}", xy=(x1[i] + w1, te_k[i]), xytext=(0, 4), textcoords="offset points",
                 ha="center", va="bottom", fontsize=11, fontweight="bold", color="#166534")
    ax1.annotate(f"Tổng: {tot_k[i]:,}", xy=(x1[i], 8350), ha="center", va="bottom",
                 fontsize=14, fontweight="bold", color="#0F172A")

ax1.set_ylabel("Số lượng ảnh", fontsize=12, fontweight="bold", color="#1E293B", labelpad=10)
ax1.set_title(
    f"Phân bố số lượng ảnh nhóm Known (Ảnh thật MS_COCO và 3 bộ sinh AI huấn luyện)\n"
    f"Tổng sử dụng: {sum_known:,} ảnh (Train: {sum(tr_k):,} | Validation: {sum(va_k):,} | Test: {sum(te_k):,})",
    fontsize=13, fontweight="bold", color="#0F172A", pad=16
)
ax1.set_xticks(x1)
ax1.set_xticklabels(known_labels, fontsize=10.5, fontweight="bold", color="#1E293B")
ax1.set_ylim(0, 11200)
ax1.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1", zorder=0)
ax1.set_axisbelow(True)
ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.5)

plt.tight_layout()
p1 = os.path.join(out_dir, "chart_models_known.png")
plt.savefig(p1, dpi=300)
plt.close(fig1)
print("Saved:", p1)

# ==============================================================================
# BIỂU ĐỒ 2: NHÓM UNSEEN (2 BỘ SINH AI CHƯA TỪNG THẤY: SD 3 & MIDJOURNEY V6)
# ==============================================================================
unseen_models = ["Stable_Diffusion_3", "Midjourney_V6"]
unseen_labels = ["Stable Diffusion 3\n", "Midjourney V6\n"]

tr_u_hidden = [int(pivot.loc["train", m]) for m in unseen_models]
va_u_hidden = [int(pivot.loc["validation", m]) for m in unseen_models]
te_u_used   = [int(pivot.loc["test", m]) for m in unseen_models]
sum_unseen_used = sum(te_u_used)
sum_unseen_hidden = sum(tr_u_hidden) + sum(va_u_hidden)

x2 = np.arange(len(unseen_models))
w2 = 0.22

fig2, ax2 = plt.subplots(figsize=(10.5, 6.6), dpi=300)
fig2.patch.set_facecolor("#FFFFFF")
ax2.set_facecolor("#F8FAFC")

# Cột Test thực sự sử dụng
ax2.bar(x2, te_u_used, w2,
        label=f"Tập Test sử dụng ({te_u_used[0]:,} ảnh/model)",
        color=C_TEST, edgecolor=C_TEST, linewidth=1, zorder=3)

for i in range(len(unseen_models)):
    ax2.annotate(f"{te_u_used[i]:,}", xy=(x2[i], te_u_used[i]), xytext=(0, 5), textcoords="offset points",
                 ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#166534")

ax2.set_ylabel("Số lượng ảnh", fontsize=12, fontweight="bold", color="#1E293B", labelpad=10)
ax2.set_title(
    f"Phân bố số lượng ảnh nhóm dữ liệu không nằm trong quá trình huấn luyện\n"
    f"Tổng sử dụng: {sum_unseen_used:,}",
    fontsize=12.8, fontweight="bold", color="#0F172A", pad=16
)
ax2.set_xticks(x2)
ax2.set_xticklabels(unseen_labels, fontsize=11, fontweight="bold", color="#1E293B")
ax2.set_xlim(-0.6, 1.6)
ax2.set_ylim(0, 11800)
ax2.grid(axis="y", linestyle="--", alpha=0.5, color="#CBD5E1", zorder=0)
ax2.set_axisbelow(True)
ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10)

plt.tight_layout()
p2 = os.path.join(out_dir, "chart_models_unseen.png")
plt.savefig(p2, dpi=300)
plt.close(fig2)
print("Saved:", p2)

