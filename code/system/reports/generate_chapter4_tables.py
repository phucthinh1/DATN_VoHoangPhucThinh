# -*- coding: utf-8 -*-
"""
code/system/reports/generate_chapter4_tables.py
Đồ án tốt nghiệp: Phát hiện ảnh do AI sinh (Defactify Dataset)

Tổng hợp và xuất trọn bộ Bảng Thực nghiệm Nội bộ Chương 4 (Bước 1 + tích hợp tự động Bước 2 Blur):
  - Bảng 1.1  : Ablation Đa phương thức & Cơ chế Dung hợp (Stage B+C, 14 mô hình, Clean Test 43,800 ảnh)
  - Bảng 1.2a : Đối chứng checkpoints/ (Stage A) vs. checkpoints_2/ (Stage B+C) trên Clean Test (chỉ rõ ▲/▼)
  - Bảng 1.2b : Đối chứng checkpoints/ (Stage A) vs. checkpoints_2/ (Stage B+C) trên Độ bền nén JPEG Q=90,70,50,30
  - Bảng 1.3a..1.3d : Phân rã theo 5 bộ sinh (Known/Unseen) tách gọn thành 4 bảng (3 nhánh đơn + 1 nhóm Fusion)
  - Bảng 1.4  : Tổng hợp Độ bền Suy giảm Nội bộ (JPEG Q=90..30 + tự động ghép Gaussian Blur σ=1, 2 khi có)

Tất cả bảng đều xuất song song 2 định dạng:
  - `.md`  : Gọn đẹp, trực quan, sẵn sàng đưa thẳng vào báo cáo Word/LaTeX.
  - `.csv` : Đầy đủ 100% mọi chỉ số (AUC, AP, Bal-ACC, Real ACC, Fake ACC, Macro-F1, Binary F1, Precision, FPR).

Bảo toàn 100% dữ liệu gốc: Chỉ ĐỌC từ `checkpoints/`, `checkpoints_2/`, `reports/blur_robustness/`,
và chỉ GHI vào `code/system/reports/chapter4_tables/`.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = CURRENT_DIR.parent
STAGE_A_EVAL_DIR = SYSTEM_DIR / "checkpoints" / "stage2" / "evaluation"
STAGE_BC_EVAL_DIR = SYSTEM_DIR / "checkpoints_2" / "stage2" / "evaluation"
BLUR_JSON_PATH = CURRENT_DIR / "blur_robustness" / "blur_robustness.json"
OUT_DIR = CURRENT_DIR / "chapter4_tables"

KNOWN_GENS = ("Stable_Diffusion_2.1", "Stable_Diffusion_XL", "DALL-E_3")
UNSEEN_GENS = ("Stable_Diffusion_3", "Midjourney_V6")
ALL_GENS = KNOWN_GENS + UNSEEN_GENS

MODEL_LABELS: Dict[str, Tuple[str, str]] = {
    "spatial_branch_head": ("Spatial (EfficientNet-B0 Head)", "Spatial 1280-D (Linear)"),
    "semantic_probe": ("Semantic (CLIP ViT-B/16 Probe)", "CLIP 512-D (Linear)"),
    "spectral_branch_head": ("Spectral (FFT CNN Head)", "FFT 256-D (Linear)"),
    "ablation_spatial": ("Ablation: Spatial (MLP)", "Spatial 1280-D"),
    "ablation_semantic": ("Ablation: Semantic CLIP (MLP)", "CLIP 512-D"),
    "ablation_spectral": ("Ablation: Spectral FFT (MLP)", "FFT 256-D"),
    "ablation_spatial_semantic": ("Ablation: Spatial + CLIP", "Spa + CLIP (1792-D)"),
    "ablation_spatial_spectral": ("Ablation: Spatial + FFT", "Spa + FFT (1536-D)"),
    "ablation_semantic_spectral": ("Ablation: CLIP + FFT", "CLIP + FFT (768-D)"),
    "ablation_all_branches": ("Ablation: All 3 Branches (MLP)", "3 nhánh (2048-D)"),
    "fusion_baseline": ("Fusion Baseline (p=0.0)", "3 nhánh (2048-D)"),
    "fusion_branch_dropout": ("Fusion Dropout (p=0.15)", "3 nhánh (2048-D)"),
    "fusion_gated_safe": ("★ Fusion Gated Safe (τ=0, T*)", "3 nhánh + Gate"),
    "fusion_gated_calibrated": ("★ Fusion Gated Calibrated (τ*, T*)", "3 nhánh + Gate"),
}

TABLE_1_1_ORDER = [
    "spatial_branch_head",
    "semantic_probe",
    "spectral_branch_head",
    "ablation_spatial",
    "ablation_semantic",
    "ablation_spectral",
    "ablation_spatial_semantic",
    "ablation_spatial_spectral",
    "ablation_semantic_spectral",
    "fusion_baseline",
    "fusion_branch_dropout",
    "fusion_gated_safe",
    "fusion_gated_calibrated",
]

TABLE_1_2_ORDER = [
    "spatial_branch_head",
    "semantic_probe",
    "spectral_branch_head",
    "ablation_spatial",
    "ablation_semantic",
    "ablation_spectral",
    "ablation_semantic_spectral",
    "fusion_baseline",
    "fusion_branch_dropout",
    "fusion_gated_safe",
    "fusion_gated_calibrated",
]


# ==============================================================================
# TÍNH CHỈ SỐ CHÍNH XÁC TỪ (TP, FP, TN, FN) — KHÔNG CẦN CHẠY LẠI GPU
# ==============================================================================
def compute_cm_derived(block: Mapping[str, Any]) -> Dict[str, float]:
    """Tính Real ACC (TNR), Fake ACC (Recall), F1_Real, F1_Fake, Macro-F1 từ (tp, fp, tn, fn)."""
    tp = float(block.get("tp", 0.0))
    fp = float(block.get("fp", 0.0))
    tn = float(block.get("tn", 0.0))
    fn = float(block.get("fn", 0.0))

    real_acc = tn / (tn + fp) if (tn + fp) > 0 else (1.0 - float(block.get("fpr", 0.0)))
    fake_acc = tp / (tp + fn) if (tp + fn) > 0 else float(block.get("recall", 0.0))
    f1_fake = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else float(block.get("f1", 0.0))
    f1_real = (2.0 * tn) / (2.0 * tn + fp + fn) if (2.0 * tn + fp + fn) > 0 else 0.0
    macro_f1 = 0.5 * (f1_real + f1_fake)
    bal_acc = 0.5 * (real_acc + fake_acc)
    return {
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "f1_real": f1_real,
        "f1_fake": f1_fake,
        "macro_f1": macro_f1,
        "balanced_acc_cm": bal_acc,
    }


def extract_model_metrics(eval_entry: Mapping[str, Any]) -> Dict[str, float]:
    """Rút trọn bộ chỉ số tổng hợp & từng generator của 1 mô hình ở 1 kịch bản (Clean / JPEG / Blur)."""
    ov = eval_entry["overall"]
    mk = eval_entry["macro_avg_known"]
    mu = eval_entry["macro_avg_unseen"]
    ma = eval_entry["macro_avg_all"]
    pg = eval_entry["per_generator"]

    ov_cm = compute_cm_derived(ov)
    gen_cm = {g: compute_cm_derived(pg[g]) for g in ALL_GENS}

    known_macro_f1 = sum(gen_cm[g]["macro_f1"] for g in KNOWN_GENS) / len(KNOWN_GENS)
    unseen_macro_f1 = sum(gen_cm[g]["macro_f1"] for g in UNSEEN_GENS) / len(UNSEEN_GENS)
    all5_macro_f1 = sum(gen_cm[g]["macro_f1"] for g in ALL_GENS) / len(ALL_GENS)

    res: Dict[str, float] = {
        "known_auc": float(mk["auc"]),
        "known_ap": float(mk["ap"]),
        "known_bal_acc": float(mk["balanced_acc"]),
        "known_fake_acc": float(mk["recall"]),
        "known_macro_f1": float(known_macro_f1),
        "unseen_auc": float(mu["auc"]),
        "unseen_ap": float(mu["ap"]),
        "unseen_bal_acc": float(mu["balanced_acc"]),
        "unseen_fake_acc": float(mu["recall"]),
        "unseen_macro_f1": float(unseen_macro_f1),
        "all5_auc": float(ma["auc"]),
        "all5_ap": float(ma["ap"]),
        "all5_bal_acc": float(ma["balanced_acc"]),
        "all5_fake_acc": float(ma["recall"]),
        "all5_macro_f1": float(all5_macro_f1),
        "real_acc": float(ov_cm["real_acc"]),
        "real_fpr": float(ov["fpr"]),
        "overall_auc": float(ov["auc"]),
        "overall_ap": float(ov["ap"]),
        "overall_acc": float(ov["acc"]),
        "overall_bal_acc": float(ov["balanced_acc"]),
        "overall_fake_acc": float(ov["recall"]),
        "overall_precision": float(ov["precision"]),
        "overall_f1_fake": float(ov_cm["f1_fake"]),
        "overall_f1_real": float(ov_cm["f1_real"]),
        "overall_macro_f1": float(ov_cm["macro_f1"]),
    }
    for g in ALL_GENS:
        short = {
            "Stable_Diffusion_2.1": "sd21",
            "Stable_Diffusion_XL": "sdxl",
            "DALL-E_3": "dalle3",
            "Stable_Diffusion_3": "sd3",
            "Midjourney_V6": "mj6",
        }[g]
        res[f"{short}_auc"] = float(pg[g]["auc"])
        res[f"{short}_ap"] = float(pg[g]["ap"])
        res[f"{short}_bal_acc"] = float(pg[g]["balanced_acc"])
        res[f"{short}_fake_acc"] = float(pg[g]["recall"])
        res[f"{short}_macro_f1"] = float(gen_cm[g]["macro_f1"])
    return res


def load_profile_data(eval_dir: Path) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
    clean_raw = json.loads((eval_dir / "clean_test.json").read_text(encoding="utf-8"))
    jpeg_raw = json.loads((eval_dir / "jpeg_robustness.json").read_text(encoding="utf-8"))

    clean_map: Dict[str, Dict[str, float]] = {}
    for m_key, payload in clean_raw.items():
        clean_map[m_key] = extract_model_metrics(payload["test_clean"])

    jpeg_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    for q_key, models_dict in jpeg_raw["by_quality"].items():
        jpeg_map[q_key] = {}
        for m_key, entry in models_dict.items():
            jpeg_map[q_key][m_key] = extract_model_metrics(entry)

    return clean_map, jpeg_map


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def fmt_pct(x: float) -> str:
    return f"{x * 100.0:.2f}%"


def fmt_auc(x: float) -> str:
    return f"{x:.4f}"


def fmt_delta_pct(d: float, eps: float = 0.0005) -> str:
    if abs(d) < eps:
        return "`0.00%`"
    arrow = "▲" if d > 0 else "▼"
    return f"`{arrow} {d * 100.0:+.2f}%`"


def fmt_delta_auc(d: float, eps: float = 0.00005) -> str:
    if abs(d) < eps:
        return "`0.0000`"
    arrow = "▲" if d > 0 else "▼"
    return f"`{arrow} {d:+.4f}`"


# ==============================================================================
# XÂY DỰNG CÁC BẢNG CHƯƠNG 4
# ==============================================================================
def build_table_1_1(bc_clean: Mapping[str, Dict[str, float]]) -> Tuple[str, List[Dict[str, Any]]]:
    csv_rows: List[Dict[str, Any]] = []
    for k in TABLE_1_1_ORDER:
        if k not in bc_clean:
            continue
        m = bc_clean[k]
        name, comp = MODEL_LABELS[k]
        csv_rows.append({"model_key": k, "model_name": name, "components": comp, **m})

    lines = [
        "## Bảng 1.1 — Ablation Đa phương thức & Cơ chế Dung hợp (`checkpoints_2/` — Stage B+C, Clean Test `43,800` ảnh)",
        "",
        "> Đánh giá nội bộ hệ thống trên toàn bộ `43,800` ảnh Test (`7,300` ảnh thật `MS_COCO` + `5 × 7,300` ảnh AI). "
        "File CSV `table_1_1_ablation_full.csv` chứa trọn bộ 36 cột chỉ số.",
        "",
        "| Mô hình / Cấu hình | Thành phần | Known AUC | **Unseen AUC** | All-5 AUC | Unseen AP | **Real ACC** *(TNR)* | Known Fake ACC | **Unseen Fake ACC** | **Unseen Bal-ACC** | All-5 Bal-ACC | **Overall Macro-F1** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in TABLE_1_1_ORDER:
        if k not in bc_clean:
            continue
        m = bc_clean[k]
        name, comp = MODEL_LABELS[k]
        bold = k == "fusion_gated_calibrated"
        b = "**" if bold else ""
        lines.append(
            f"| {b}{name}{b} | {comp} | "
            f"`{fmt_auc(m['known_auc'])}` | {b}`{fmt_auc(m['unseen_auc'])}`{b} | `{fmt_auc(m['all5_auc'])}` | "
            f"`{fmt_auc(m['unseen_ap'])}` | `{fmt_pct(m['real_acc'])}` | `{fmt_pct(m['known_fake_acc'])}` | "
            f"{b}`{fmt_pct(m['unseen_fake_acc'])}`{b} | {b}`{fmt_pct(m['unseen_bal_acc'])}`{b} | "
            f"`{fmt_pct(m['all5_bal_acc'])}` | {b}`{fmt_pct(m['overall_macro_f1'])}`{b} |"
        )
    return "\n".join(lines), csv_rows


def build_table_1_2a(
    a_clean: Mapping[str, Dict[str, float]],
    bc_clean: Mapping[str, Dict[str, float]],
) -> Tuple[str, List[Dict[str, Any]]]:
    csv_rows: List[Dict[str, Any]] = []
    lines = [
        "## Bảng 1.2a — Đối chứng `checkpoints/` (Stage A: Không Augmentation) vs. `checkpoints_2/` (Stage B+C: Có Augmentation + FFT 4ch Radial) trên Clean Test (`43,800` ảnh)",
        "",
        "> Ghi chú trung thực cả các chỉ số cải thiện (`▲`) lẫn các chỉ số sụt giảm (`▼`). Nhánh `Semantic (CLIP Probe)` được giữ nguyên giữa 2 giai đoạn nên `Δ = 0`.",
        "",
        "| Mô hình | Known AUC (A → B+C) | **Unseen AUC (A → B+C / Δ)** | All-5 AUC (Δ) | **Real ACC (A → B+C / Δ)** | Unseen Fake ACC (A → B+C / Δ) | **Unseen Bal-ACC (A → B+C / Δ)** | **Overall Macro-F1 (A → B+C / Δ)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in TABLE_1_2_ORDER:
        if k not in a_clean or k not in bc_clean:
            continue
        ma, mb = a_clean[k], bc_clean[k]
        name, _ = MODEL_LABELS[k]
        csv_rows.append(
            {
                "model_key": k,
                "model_name": name,
                "stageA_known_auc": ma["known_auc"],
                "stageBC_known_auc": mb["known_auc"],
                "delta_known_auc": mb["known_auc"] - ma["known_auc"],
                "stageA_unseen_auc": ma["unseen_auc"],
                "stageBC_unseen_auc": mb["unseen_auc"],
                "delta_unseen_auc": mb["unseen_auc"] - ma["unseen_auc"],
                "stageA_all5_auc": ma["all5_auc"],
                "stageBC_all5_auc": mb["all5_auc"],
                "delta_all5_auc": mb["all5_auc"] - ma["all5_auc"],
                "stageA_real_acc": ma["real_acc"],
                "stageBC_real_acc": mb["real_acc"],
                "delta_real_acc": mb["real_acc"] - ma["real_acc"],
                "stageA_unseen_fake_acc": ma["unseen_fake_acc"],
                "stageBC_unseen_fake_acc": mb["unseen_fake_acc"],
                "delta_unseen_fake_acc": mb["unseen_fake_acc"] - ma["unseen_fake_acc"],
                "stageA_unseen_bal_acc": ma["unseen_bal_acc"],
                "stageBC_unseen_bal_acc": mb["unseen_bal_acc"],
                "delta_unseen_bal_acc": mb["unseen_bal_acc"] - ma["unseen_bal_acc"],
                "stageA_overall_macro_f1": ma["overall_macro_f1"],
                "stageBC_overall_macro_f1": mb["overall_macro_f1"],
                "delta_overall_macro_f1": mb["overall_macro_f1"] - ma["overall_macro_f1"],
            }
        )
        b = "**" if k == "fusion_gated_calibrated" else ""
        lines.append(
            f"| {b}{name}{b} | "
            f"`{fmt_auc(ma['known_auc'])}` → `{fmt_auc(mb['known_auc'])}` | "
            f"`{fmt_auc(ma['unseen_auc'])}` → `{fmt_auc(mb['unseen_auc'])}` ({fmt_delta_auc(mb['unseen_auc'] - ma['unseen_auc'])}) | "
            f"`{fmt_auc(mb['all5_auc'])}` ({fmt_delta_auc(mb['all5_auc'] - ma['all5_auc'])}) | "
            f"`{fmt_pct(ma['real_acc'])}` → `{fmt_pct(mb['real_acc'])}` ({fmt_delta_pct(mb['real_acc'] - ma['real_acc'])}) | "
            f"`{fmt_pct(ma['unseen_fake_acc'])}` → `{fmt_pct(mb['unseen_fake_acc'])}` ({fmt_delta_pct(mb['unseen_fake_acc'] - ma['unseen_fake_acc'])}) | "
            f"`{fmt_pct(ma['unseen_bal_acc'])}` → `{fmt_pct(mb['unseen_bal_acc'])}` ({fmt_delta_pct(mb['unseen_bal_acc'] - ma['unseen_bal_acc'])}) | "
            f"`{fmt_pct(ma['overall_macro_f1'])}` → `{fmt_pct(mb['overall_macro_f1'])}` ({fmt_delta_pct(mb['overall_macro_f1'] - ma['overall_macro_f1'])}) |"
        )
    return "\n".join(lines), csv_rows


def build_table_1_2b(
    a_jpeg: Mapping[str, Mapping[str, Dict[str, float]]],
    bc_jpeg: Mapping[str, Mapping[str, Dict[str, float]]],
) -> Tuple[str, List[Dict[str, Any]]]:
    csv_rows: List[Dict[str, Any]] = []
    qs = ("jpeg_90", "jpeg_70", "jpeg_50", "jpeg_30")

    lines = [
        "## Bảng 1.2b — Đối chứng Độ bền nén JPEG (`Q = 90, 70, 50, 30`): `checkpoints/` (Stage A) vs. `checkpoints_2/` (Stage B+C) trên `43,800` ảnh/mức",
        "",
        "> Mỗi ô hiển thị **`Unseen AUC / Unseen Bal-ACC`** của Stage B+C kèm độ chênh lệch **`Δ Bal-ACC`** so với Stage A (`▲` cải thiện, `▼` giảm). "
        "File `table_1_2b_stageA_vs_stageBC_jpeg.csv` chứa đầy đủ cả `Real ACC`, `Unseen Fake ACC`, `Overall Macro-F1` ở từng mức Q.",
        "",
        "| Mô hình | `JPEG Q=90`<br>B+C `AUC / Bal` (`Δ Bal`) | `JPEG Q=70`<br>B+C `AUC / Bal` (`Δ Bal`) | **`JPEG Q=50`**<br>B+C `AUC / Bal` (`Δ Bal` / `Real ACC`) | **`JPEG Q=30`**<br>B+C `AUC / Bal` (`Δ Bal` / `Real ACC`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k in TABLE_1_2_ORDER:
        if k not in a_jpeg["jpeg_50"] or k not in bc_jpeg["jpeg_50"]:
            continue
        name, _ = MODEL_LABELS[k]
        row_csv: Dict[str, Any] = {"model_key": k, "model_name": name}
        cells: List[str] = []
        for q_key in qs:
            ma = a_jpeg[q_key][k]
            mb = bc_jpeg[q_key][k]
            d_auc = mb["unseen_auc"] - ma["unseen_auc"]
            d_bal = mb["unseen_bal_acc"] - ma["unseen_bal_acc"]
            row_csv[f"{q_key}_A_unseen_auc"] = ma["unseen_auc"]
            row_csv[f"{q_key}_BC_unseen_auc"] = mb["unseen_auc"]
            row_csv[f"{q_key}_delta_unseen_auc"] = d_auc
            row_csv[f"{q_key}_A_unseen_bal"] = ma["unseen_bal_acc"]
            row_csv[f"{q_key}_BC_unseen_bal"] = mb["unseen_bal_acc"]
            row_csv[f"{q_key}_delta_unseen_bal"] = d_bal
            row_csv[f"{q_key}_A_real_acc"] = ma["real_acc"]
            row_csv[f"{q_key}_BC_real_acc"] = mb["real_acc"]
            row_csv[f"{q_key}_A_unseen_fake_acc"] = ma["unseen_fake_acc"]
            row_csv[f"{q_key}_BC_unseen_fake_acc"] = mb["unseen_fake_acc"]
            row_csv[f"{q_key}_BC_overall_macro_f1"] = mb["overall_macro_f1"]

            if q_key in ("jpeg_50", "jpeg_30"):
                cells.append(
                    f"`{fmt_auc(mb['unseen_auc'])}` / `{fmt_pct(mb['unseen_bal_acc'])}` "
                    f"({fmt_delta_pct(d_bal)}; Real `{fmt_pct(mb['real_acc'])}`)"
                )
            else:
                cells.append(
                    f"`{fmt_auc(mb['unseen_auc'])}` / `{fmt_pct(mb['unseen_bal_acc'])}` ({fmt_delta_pct(d_bal)})"
                )
        csv_rows.append(row_csv)
        b = "**" if k == "fusion_gated_calibrated" else ""
        lines.append(f"| {b}{name}{b} | " + " | ".join(cells) + " |")

    return "\n".join(lines), csv_rows


def build_table_1_3_split(
    a_clean: Mapping[str, Dict[str, float]],
    bc_clean: Mapping[str, Dict[str, float]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Tách Bảng 1.3 thành 4 bảng con cực kỳ gọn đẹp theo đúng góp ý:
      - 1.3a: Nhánh Spatial (EfficientNet-B0)
      - 1.3b: Nhánh Semantic (CLIP ViT-B/16)
      - 1.3c: Nhánh Spectral (FFT CNN)
      - 1.3d: Nhóm các Mô hình Fusion 3 nhánh
    Chỉ hiển thị các chỉ số cốt lõi: Real ACC (MS_COCO) + cặp `AUC / Bal-ACC` cho từng bộ sinh!
    """
    sections = [
        (
            "### Bảng 1.3a — Phân rã theo Bộ sinh: Nhánh `Spatial (EfficientNet-B0)`",
            [
                ("Stage A (`checkpoints/`)", "spatial_branch_head", a_clean["spatial_branch_head"]),
                ("Stage A (`checkpoints/`)", "ablation_spatial", a_clean["ablation_spatial"]),
                ("Stage B+C (`checkpoints_2/`)", "spatial_branch_head", bc_clean["spatial_branch_head"]),
                ("Stage B+C (`checkpoints_2/`)", "ablation_spatial", bc_clean["ablation_spatial"]),
            ],
        ),
        (
            "### Bảng 1.3b — Phân rã theo Bộ sinh: Nhánh `Semantic (CLIP ViT-B/16)`",
            [
                ("Dùng chung (A & B+C)", "semantic_probe", bc_clean["semantic_probe"]),
                ("Dùng chung (A & B+C)", "ablation_semantic", bc_clean["ablation_semantic"]),
            ],
        ),
        (
            "### Bảng 1.3c — Phân rã theo Bộ sinh: Nhánh `Spectral (FFT CNN)`",
            [
                ("Stage A (1ch Raw)", "spectral_branch_head", a_clean["spectral_branch_head"]),
                ("Stage A (1ch Raw)", "ablation_spectral", a_clean["ablation_spectral"]),
                ("Stage B+C (4ch+Hann+Radial)", "spectral_branch_head", bc_clean["spectral_branch_head"]),
                ("Stage B+C (4ch+Hann+Radial)", "ablation_spectral", bc_clean["ablation_spectral"]),
            ],
        ),
        (
            "### Bảng 1.3d — Phân rã theo Bộ sinh: Nhóm Mô hình `Fusion 3 nhánh` (`2048-D`)",
            [
                ("Stage A (`checkpoints/`)", "fusion_baseline", a_clean["fusion_baseline"]),
                ("Stage A (`checkpoints/`)", "fusion_branch_dropout", a_clean["fusion_branch_dropout"]),
                ("Stage A (`checkpoints/`)", "fusion_gated_safe", a_clean["fusion_gated_safe"]),
                ("Stage A (`checkpoints/`)", "fusion_gated_calibrated", a_clean["fusion_gated_calibrated"]),
                ("Stage B+C (`checkpoints_2/`)", "fusion_baseline", bc_clean["fusion_baseline"]),
                ("Stage B+C (`checkpoints_2/`)", "fusion_branch_dropout", bc_clean["fusion_branch_dropout"]),
                ("Stage B+C (`checkpoints_2/`)", "fusion_gated_safe", bc_clean["fusion_gated_safe"]),
                ("Stage B+C (`checkpoints_2/`)", "fusion_gated_calibrated", bc_clean["fusion_gated_calibrated"]),
            ],
        ),
    ]

    csv_rows: List[Dict[str, Any]] = []
    md_parts = [
        "## Bảng 1.3 (Tách 4 Bảng con) — Phân rã Hiệu năng Theo 5 Bộ sinh (`Clean Test 43,800` ảnh)",
        "",
        "> Mỗi ô bộ sinh hiển thị gọn 2 chỉ số cốt lõi **`ROC-AUC / Balanced ACC`** (cặp 1:1 với `7,300` ảnh thật `MS_COCO`). "
        "Toàn bộ chỉ số chi tiết (kể cả `AP`, `Fake ACC`, `Macro-F1`) được lưu trong `table_1_3_per_generator_full.csv`.",
        "",
    ]

    for title, items in sections:
        md_parts.append(title)
        md_parts.append("")
        md_parts.append(
            "| Phiên bản | Mô hình | Real ACC (`MS_COCO`) | `SD 2.1` *(Known)*<br>`AUC / Bal` | `SDXL` *(Known)*<br>`AUC / Bal` | `DALL-E 3` *(Known)*<br>`AUC / Bal` | **`SD 3` *(Unseen)***<br>`AUC / Bal` | **`MJ V6` *(Unseen)***<br>`AUC / Bal` | **Unseen Macro**<br>`AUC / Bal` |"
        )
        md_parts.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for prof_tag, m_key, m in items:
            name, _ = MODEL_LABELS[m_key]
            is_star = ("B+C" in prof_tag) and (m_key == "fusion_gated_calibrated")
            b = "**" if is_star else ""
            md_parts.append(
                f"| {prof_tag} | {b}{name}{b} | `{fmt_pct(m['real_acc'])}` | "
                f"`{fmt_auc(m['sd21_auc'])}` / `{fmt_pct(m['sd21_bal_acc'])}` | "
                f"`{fmt_auc(m['sdxl_auc'])}` / `{fmt_pct(m['sdxl_bal_acc'])}` | "
                f"`{fmt_auc(m['dalle3_auc'])}` / `{fmt_pct(m['dalle3_bal_acc'])}` | "
                f"{b}`{fmt_auc(m['sd3_auc'])}` / `{fmt_pct(m['sd3_bal_acc'])}`{b} | "
                f"{b}`{fmt_auc(m['mj6_auc'])}` / `{fmt_pct(m['mj6_bal_acc'])}`{b} | "
                f"{b}`{fmt_auc(m['unseen_auc'])}` / `{fmt_pct(m['unseen_bal_acc'])}`{b} |"
            )
            csv_rows.append({"section": title, "profile": prof_tag, "model_key": m_key, "model_name": name, **m})
        md_parts.append("")

    return "\n".join(md_parts), csv_rows


def build_table_1_4_blur_and_degradation(
    a_clean: Mapping[str, Dict[str, float]],
    bc_clean: Mapping[str, Dict[str, float]],
    bc_jpeg: Mapping[str, Mapping[str, Dict[str, float]]],
    blur_json_path: Path,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Bảng 1.4 — Tổng hợp Độ bền Suy giảm Nội bộ (`checkpoints_2/` trên JPEG & `Stage A vs Stage B+C` trên Gaussian Blur σ=1, 2).
    Tự động cập nhật đầy đủ bảng Blur ngay sau khi Bước 2 chạy xong!
    """
    focus_models = [
        "spatial_branch_head",
        "semantic_probe",
        "ablation_semantic",
        "spectral_branch_head",
        "fusion_baseline",
        "fusion_branch_dropout",
        "fusion_gated_safe",
        "fusion_gated_calibrated",
    ]
    csv_rows: List[Dict[str, Any]] = []
    lines = [
        "## Bảng 1.4 — Tổng hợp Độ bền Suy giảm Nội bộ Hệ thống 3 Nhánh (`43,800` ảnh Test — Không kèm SPAI)",
        "",
        "### Bảng 1.4a — Đường cong Độ bền Nén JPEG của `checkpoints_2/` (Stage B+C: `Clean → Q=90 → Q=70 → Q=50 → Q=30`)",
        "",
        "| Mô hình (`checkpoints_2/`) | `Clean`<br>`Unseen AUC / Bal` | `JPEG Q=90`<br>`Unseen AUC / Bal` | `JPEG Q=70`<br>`Unseen AUC / Bal` | `JPEG Q=50`<br>`Unseen AUC / Bal` | `JPEG Q=30`<br>`Unseen AUC / Bal` | Độ sụt `Clean → Q=30` (`Δ AUC / Δ Bal`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in focus_models:
        if k not in bc_clean:
            continue
        name, _ = MODEL_LABELS[k]
        mc = bc_clean[k]
        m90 = bc_jpeg["jpeg_90"][k]
        m70 = bc_jpeg["jpeg_70"][k]
        m50 = bc_jpeg["jpeg_50"][k]
        m30 = bc_jpeg["jpeg_30"][k]
        b = "**" if k == "fusion_gated_calibrated" else ""
        lines.append(
            f"| {b}{name}{b} | "
            f"`{fmt_auc(mc['unseen_auc'])}` / `{fmt_pct(mc['unseen_bal_acc'])}` | "
            f"`{fmt_auc(m90['unseen_auc'])}` / `{fmt_pct(m90['unseen_bal_acc'])}` | "
            f"`{fmt_auc(m70['unseen_auc'])}` / `{fmt_pct(m70['unseen_bal_acc'])}` | "
            f"`{fmt_auc(m50['unseen_auc'])}` / `{fmt_pct(m50['unseen_bal_acc'])}` | "
            f"`{fmt_auc(m30['unseen_auc'])}` / `{fmt_pct(m30['unseen_bal_acc'])}` | "
            f"{fmt_delta_auc(m30['unseen_auc'] - mc['unseen_auc'])} / {fmt_delta_pct(m30['unseen_bal_acc'] - mc['unseen_bal_acc'])} |"
        )
        csv_rows.append(
            {
                "degradation": "jpeg",
                "profile": "Stage_BC",
                "model_key": k,
                "model_name": name,
                "clean_unseen_auc": mc["unseen_auc"],
                "clean_unseen_bal": mc["unseen_bal_acc"],
                "q90_unseen_auc": m90["unseen_auc"],
                "q90_unseen_bal": m90["unseen_bal_acc"],
                "q70_unseen_auc": m70["unseen_auc"],
                "q70_unseen_bal": m70["unseen_bal_acc"],
                "q50_unseen_auc": m50["unseen_auc"],
                "q50_unseen_bal": m50["unseen_bal_acc"],
                "q30_unseen_auc": m30["unseen_auc"],
                "q30_unseen_bal": m30["unseen_bal_acc"],
            }
        )

    lines.append("")
    if blur_json_path.is_file():
        blur_data = json.loads(blur_json_path.read_text(encoding="utf-8"))
        sigmas = blur_data.get("sigmas_evaluated", [])
        lines.extend(
            [
                f"### Bảng 1.4b — Độ bền Làm mờ `Gaussian Blur (σ = {', '.join(str(s) for s in sigmas)})`: Đối chứng `checkpoints/` (Stage A) vs. `checkpoints_2/` (Stage B+C) trên `43,800` ảnh",
                "",
                "| Mô hình | Clean `Unseen AUC / Bal`<br>(Stage A → Stage B+C) | **`Blur σ=1.0`**<br>Stage A `AUC / Bal` | **`Blur σ=1.0`**<br>Stage B+C `AUC / Bal` (`Δ Bal` vs A) | **`Blur σ=2.0`**<br>Stage A `AUC / Bal` | **`Blur σ=2.0`**<br>Stage B+C `AUC / Bal` (`Δ Bal` vs A) | `Real ACC` Stage B+C (`σ=1 / σ=2`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k in TABLE_1_2_ORDER:
            if k not in a_clean or k not in bc_clean:
                continue
            s1_a = blur_data["by_sigma"].get("sigma_1.0", {}).get("stage_a", {}).get(k)
            s1_b = blur_data["by_sigma"].get("sigma_1.0", {}).get("stage_bc", {}).get(k)
            s2_a = blur_data["by_sigma"].get("sigma_2.0", {}).get("stage_a", {}).get(k)
            s2_b = blur_data["by_sigma"].get("sigma_2.0", {}).get("stage_bc", {}).get(k)
            if not (s1_a and s1_b and s2_a and s2_b):
                continue
            m1a, m1b = extract_model_metrics(s1_a), extract_model_metrics(s1_b)
            m2a, m2b = extract_model_metrics(s2_a), extract_model_metrics(s2_b)
            mca, mcb = a_clean[k], bc_clean[k]
            name, _ = MODEL_LABELS[k]
            b = "**" if k == "fusion_gated_calibrated" else ""
            lines.append(
                f"| {b}{name}{b} | "
                f"`{fmt_auc(mca['unseen_auc'])}/{fmt_pct(mca['unseen_bal_acc'])}` → `{fmt_auc(mcb['unseen_auc'])}/{fmt_pct(mcb['unseen_bal_acc'])}` | "
                f"`{fmt_auc(m1a['unseen_auc'])}` / `{fmt_pct(m1a['unseen_bal_acc'])}` | "
                f"{b}`{fmt_auc(m1b['unseen_auc'])}` / `{fmt_pct(m1b['unseen_bal_acc'])}`{b} ({fmt_delta_pct(m1b['unseen_bal_acc'] - m1a['unseen_bal_acc'])}) | "
                f"`{fmt_auc(m2a['unseen_auc'])}` / `{fmt_pct(m2a['unseen_bal_acc'])}` | "
                f"{b}`{fmt_auc(m2b['unseen_auc'])}` / `{fmt_pct(m2b['unseen_bal_acc'])}`{b} ({fmt_delta_pct(m2b['unseen_bal_acc'] - m2a['unseen_bal_acc'])}) | "
                f"`{fmt_pct(m1b['real_acc'])}` / `{fmt_pct(m2b['real_acc'])}` |"
            )
            csv_rows.append(
                {
                    "degradation": "gaussian_blur",
                    "profile": "StageA_vs_StageBC",
                    "model_key": k,
                    "model_name": name,
                    "clean_A_unseen_auc": mca["unseen_auc"],
                    "clean_BC_unseen_auc": mcb["unseen_auc"],
                    "s1_A_unseen_auc": m1a["unseen_auc"],
                    "s1_A_unseen_bal": m1a["unseen_bal_acc"],
                    "s1_BC_unseen_auc": m1b["unseen_auc"],
                    "s1_BC_unseen_bal": m1b["unseen_bal_acc"],
                    "s1_BC_real_acc": m1b["real_acc"],
                    "s1_BC_unseen_fake_acc": m1b["unseen_fake_acc"],
                    "s1_BC_overall_macro_f1": m1b["overall_macro_f1"],
                    "s2_A_unseen_auc": m2a["unseen_auc"],
                    "s2_A_unseen_bal": m2a["unseen_bal_acc"],
                    "s2_BC_unseen_auc": m2b["unseen_auc"],
                    "s2_BC_unseen_bal": m2b["unseen_bal_acc"],
                    "s2_BC_real_acc": m2b["real_acc"],
                    "s2_BC_unseen_fake_acc": m2b["unseen_fake_acc"],
                    "s2_BC_overall_macro_f1": m2b["overall_macro_f1"],
                }
            )
    else:
        lines.append(
            "> *[Chờ Bước 2]* Bảng 1.4b (`Gaussian Blur σ = 1, 2` trên `43,800` ảnh cho `Stage A` vs. `Stage B+C`) "
            "sẽ được tự động điền vào đây ngay sau khi `eval_blur_robustness.py` chạy xong."
        )

    return "\n".join(lines), csv_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    a_clean, a_jpeg = load_profile_data(STAGE_A_EVAL_DIR)
    bc_clean, bc_jpeg = load_profile_data(STAGE_BC_EVAL_DIR)

    md_1_1, rows_1_1 = build_table_1_1(bc_clean)
    md_1_2a, rows_1_2a = build_table_1_2a(a_clean, bc_clean)
    md_1_2b, rows_1_2b = build_table_1_2b(a_jpeg, bc_jpeg)
    md_1_3, rows_1_3 = build_table_1_3_split(a_clean, bc_clean)
    md_1_4, rows_1_4 = build_table_1_4_blur_and_degradation(a_clean, bc_clean, bc_jpeg, BLUR_JSON_PATH)

    (OUT_DIR / "table_1_1_ablation.md").write_text(md_1_1 + "\n", encoding="utf-8")
    (OUT_DIR / "table_1_2a_stageA_vs_stageBC_clean.md").write_text(md_1_2a + "\n", encoding="utf-8")
    (OUT_DIR / "table_1_2b_stageA_vs_stageBC_jpeg.md").write_text(md_1_2b + "\n", encoding="utf-8")
    (OUT_DIR / "table_1_3_per_generator_4tables.md").write_text(md_1_3 + "\n", encoding="utf-8")
    (OUT_DIR / "table_1_4_robustness_summary.md").write_text(md_1_4 + "\n", encoding="utf-8")

    write_csv(rows_1_1, OUT_DIR / "table_1_1_ablation_full.csv")
    write_csv(rows_1_2a, OUT_DIR / "table_1_2a_stageA_vs_stageBC_clean.csv")
    write_csv(rows_1_2b, OUT_DIR / "table_1_2b_stageA_vs_stageBC_jpeg.csv")
    write_csv(rows_1_3, OUT_DIR / "table_1_3_per_generator_full.csv")
    # Tách riêng CSV JPEG và CSV Blur cho sạch cột
    jpeg_rows_1_4 = [r for r in rows_1_4 if r.get("degradation") == "jpeg"]
    blur_rows_1_4 = [r for r in rows_1_4 if r.get("degradation") == "gaussian_blur"]
    write_csv(jpeg_rows_1_4, OUT_DIR / "table_1_4a_jpeg_summary.csv")
    if blur_rows_1_4:
        write_csv(blur_rows_1_4, OUT_DIR / "table_1_4b_blur_stageA_vs_stageBC.csv")

    master_sections = [
        "# TỔNG HỢP BẢNG THỰC NGHIỆM CHƯƠNG 4 (NỘI BỘ HỆ THỐNG 3 NHÁNH & ĐỐI SÁNH SOTA SPAI)",
        md_1_1,
        md_1_2a,
        md_1_2b,
        md_1_3,
        md_1_4,
    ]
    # Tự động tích hợp Bảng 1.5 (SPAI vs ★ Calibrated) nếu đã có kết quả đánh giá SPAI trên Defactify
    try:
        from generate_table_1_5_spai_vs_calibrated import build_markdown as build_md_1_5, load_all_scenarios as load_1_5, write_csvs as write_csvs_1_5
        data_1_5 = load_1_5()
        md_1_5 = build_md_1_5(data_1_5)
        (OUT_DIR / "table_1_5_spai_vs_calibrated.md").write_text(md_1_5, encoding="utf-8")
        write_csvs_1_5(data_1_5)
        master_sections.append(md_1_5.strip())
    except Exception as exc_1_5:
        print(f"[INFO] Bỏ qua tự động ghép Bảng 1.5: {exc_1_5}")

    master_md = "\n\n---\n\n".join(master_sections)
    master_path = OUT_DIR / "ALL_CHAPTER4_TABLES.md"
    master_path.write_text(master_md + "\n", encoding="utf-8")

    print(f"=== ĐÃ XUẤT THÀNH CÔNG TOÀN BỘ BẢNG CHƯƠNG 4 TẠI: {OUT_DIR} ===")
    for p in sorted(OUT_DIR.glob("*")):
        print(f"  - {p.name:<44} ({p.stat().st_size:>7,} bytes)")


if __name__ == "__main__":
    main()
