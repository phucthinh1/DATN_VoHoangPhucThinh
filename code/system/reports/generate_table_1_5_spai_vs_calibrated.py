"""Xuất Bảng 1.5: Đối sánh 1-đối-1 giữa SPAI (CVPR 2025 Pretrained) và ★ Fusion Gated Calibrated
(cùng đối chiếu tham khảo ★ Fusion Gated Safe trong CSV) trên toàn bộ 43,800 ảnh Test Defactify.

Chỉ số đầy đủ:
- ROC-AUC (Known / Unseen / All-5 / Overall & từng generator)
- AP (Balanced 1:1 macro PR-AUC cho Known / Unseen / All-5 & từng generator; kèm overall_ap trong CSV)
- Balanced ACC, Real ACC (TNR = 1 - FPR), Fake ACC (Recall), Overall ACC, Macro-F1
- Kịch bản: Clean Test, JPEG Q=70, JPEG Q=50 + Độ bền suy giảm (Clean -> Q=50).

Đọc trực tiếp kết quả đánh giá chính thức đã lưu tại:
- d:/nam_4/DATN/code/system/checkpoints_2/stage2/evaluation/
- d:/nam_4/DATN/code/system/checkpoints_spai/evaluation/
Đồng thời kiểm chứng chéo toàn vẹn 43,800 mẫu với spai_test_*.npz.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

SYSTEM_DIR = Path(__file__).resolve().parents[1]
STAGE2_EVAL_DIR = SYSTEM_DIR / "checkpoints_2" / "stage2" / "evaluation"
SPAI_EVAL_DIR = SYSTEM_DIR / "checkpoints_spai" / "evaluation"
SPAI_NPZ_DIR = SYSTEM_DIR / "checkpoints_spai" / "pred_cache"
OUT_DIR = Path(__file__).resolve().parent / "chapter4_tables"

GENERATORS: List[Tuple[str, str, str]] = [
    ("Stable_Diffusion_2.1", "SD 2.1", "Known"),
    ("Stable_Diffusion_XL", "SDXL", "Known"),
    ("DALL-E_3", "DALL-E 3", "Known"),
    ("Stable_Diffusion_3", "SD 3", "Unseen"),
    ("Midjourney_V6", "MJ V6", "Unseen"),
]

SCENARIOS: List[Tuple[str, str]] = [
    ("clean", "Clean Test"),
    ("jpeg_70", "JPEG Q=70"),
    ("jpeg_50", "JPEG Q=50"),
]


def safe_div(num: float, den: float) -> float:
    """Chia an toàn, trả về 0.0 nếu mẫu số <= 0."""
    return float(num) / float(den) if den > 0 else 0.0


def compute_cm_derived(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    """Tính Real ACC (TNR), Fake ACC (Recall), F1 AI, F1 Real và Macro-F1 từ confusion matrix."""
    real_acc = safe_div(tn, tn + fp)
    fake_acc = safe_div(tp, tp + fn)
    f1_ai = safe_div(2 * tp, 2 * tp + fp + fn)
    f1_real = safe_div(2 * tn, 2 * tn + fp + fn)
    macro_f1 = 0.5 * (f1_ai + f1_real)
    bal_acc = 0.5 * (real_acc + fake_acc)
    acc = safe_div(tp + tn, tp + fp + tn + fn)
    return {
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "bal_acc": bal_acc,
        "acc": acc,
        "f1_ai": f1_ai,
        "f1_real": f1_real,
        "macro_f1": macro_f1,
    }


def extract_full_metrics(eval_entry: Mapping[str, Any]) -> Dict[str, Any]:
    """Rút trọn bộ chỉ số tổng hợp và từng generator của 1 mô hình ở 1 kịch bản."""
    ov = eval_entry["overall"]
    mk = eval_entry["macro_avg_known"]
    mu = eval_entry["macro_avg_unseen"]
    ma = eval_entry["macro_avg_all"]
    pg = eval_entry["per_generator"]

    ov_cm = compute_cm_derived(int(ov["tp"]), int(ov["fp"]), int(ov["tn"]), int(ov["fn"]))
    out: Dict[str, Any] = {
        "num_real": int(ov["num_real"]),
        "num_ai": int(ov["num_ai"]),
        "num_samples": int(ov["num_real"]) + int(ov["num_ai"]),
        "real_acc": ov_cm["real_acc"],
        "real_fpr": float(ov["fpr"]),
        "known_auc": float(mk["auc"]),
        "known_ap": float(mk["ap"]),
        "known_bal_acc": float(mk["balanced_acc"]),
        "known_fake_acc": float(mk["recall"]),
        "unseen_auc": float(mu["auc"]),
        "unseen_ap": float(mu["ap"]),
        "unseen_bal_acc": float(mu["balanced_acc"]),
        "unseen_fake_acc": float(mu["recall"]),
        "all5_auc": float(ma["auc"]),
        "all5_ap": float(ma["ap"]),
        "all5_bal_acc": float(ma["balanced_acc"]),
        "all5_fake_acc": float(ma["recall"]),
        "overall_auc": float(ov["auc"]),
        "overall_ap": float(ov["ap"]),
        "overall_acc": float(ov["acc"]),
        "overall_bal_acc": float(ov["balanced_acc"]),
        "overall_fake_acc": float(ov["recall"]),
        "overall_precision": float(ov["precision"]),
        "overall_f1_fake": ov_cm["f1_ai"],
        "overall_f1_real": ov_cm["f1_real"],
        "overall_macro_f1": ov_cm["macro_f1"],
    }

    known_f1s: List[float] = []
    unseen_f1s: List[float] = []
    all_f1s: List[float] = []
    per_gen_out: Dict[str, Dict[str, float]] = {}

    for g_key, g_short, g_split in GENERATORS:
        ge = pg[g_key]
        gcm = compute_cm_derived(int(ge["tp"]), int(ge["fp"]), int(ge["tn"]), int(ge["fn"]))
        g_metrics = {
            "auc": float(ge["auc"]),
            "ap": float(ge["ap"]),
            "bal_acc": float(ge["balanced_acc"]),
            "fake_acc": float(ge["recall"]),
            "real_acc": gcm["real_acc"],
            "precision": float(ge["precision"]),
            "f1_fake": float(ge["f1"]),
            "f1_real": gcm["f1_real"],
            "macro_f1": gcm["macro_f1"],
            "tp": int(ge["tp"]),
            "fp": int(ge["fp"]),
            "tn": int(ge["tn"]),
            "fn": int(ge["fn"]),
        }
        per_gen_out[g_key] = g_metrics
        all_f1s.append(gcm["macro_f1"])
        if g_split == "Known":
            known_f1s.append(gcm["macro_f1"])
        else:
            unseen_f1s.append(gcm["macro_f1"])

    out["known_macro_f1"] = sum(known_f1s) / len(known_f1s)
    out["unseen_macro_f1"] = sum(unseen_f1s) / len(unseen_f1s)
    out["all5_macro_f1"] = sum(all_f1s) / len(all_f1s)
    out["per_generator"] = per_gen_out
    return out


def verify_spai_npz_integrity() -> None:
    """Kiểm chứng chéo toàn bộ 43,800 mẫu và manifest_hash từ spai_test_*.npz."""
    checks = [
        ("clean", SPAI_NPZ_DIR / "spai_test_clean.npz", -1),
        ("jpeg_70", SPAI_NPZ_DIR / "spai_test_jpeg70.npz", 70),
        ("jpeg_50", SPAI_NPZ_DIR / "spai_test_jpeg50.npz", 50),
    ]
    for name, path, expected_q in checks:
        assert path.exists(), f"Thieu cache NPZ cua SPAI: {path}"
        with np.load(path, allow_pickle=False) as z:
            done_cnt = int(z["done_mask"].sum())
            total = int(len(z["done_mask"]))
            q_val = int(z["jpeg_quality"])
            assert done_cnt == 43800 and total == 43800, f"{name}: done={done_cnt}/{total}"
            assert q_val == expected_q, f"{name}: jpeg_quality={q_val} != {expected_q}"


def load_all_scenarios() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Tải và kiểm tra đối khớp 43,800 mẫu cho Clean, JPEG Q=70, JPEG Q=50."""
    verify_spai_npz_integrity()

    with open(STAGE2_EVAL_DIR / "clean_test.json", "r", encoding="utf-8") as f:
        s2_clean = json.load(f)
    with open(STAGE2_EVAL_DIR / "jpeg_robustness.json", "r", encoding="utf-8") as f:
        s2_jpeg = json.load(f)["by_quality"]
    with open(SPAI_EVAL_DIR / "clean_test.json", "r", encoding="utf-8") as f:
        sp_clean = json.load(f)
    with open(SPAI_EVAL_DIR / "jpeg_robustness.json", "r", encoding="utf-8") as f:
        sp_jpeg = json.load(f)["by_quality"]

    data: Dict[str, Dict[str, Dict[str, Any]]] = {"clean": {}, "jpeg_70": {}, "jpeg_50": {}}

    for model_key in ("fusion_gated_calibrated", "fusion_gated_safe"):
        data["clean"][model_key] = extract_full_metrics(s2_clean[model_key]["test_clean"])
        data["jpeg_70"][model_key] = extract_full_metrics(s2_jpeg["jpeg_70"][model_key])
        data["jpeg_50"][model_key] = extract_full_metrics(s2_jpeg["jpeg_50"][model_key])

    data["clean"]["spai_pretrained"] = extract_full_metrics(sp_clean["spai_pretrained"]["test_clean"])
    data["jpeg_70"]["spai_pretrained"] = extract_full_metrics(sp_jpeg["jpeg_70"]["spai_pretrained"])
    data["jpeg_50"]["spai_pretrained"] = extract_full_metrics(sp_jpeg["jpeg_50"]["spai_pretrained"])

    for sc_key, _ in SCENARIOS:
        for mk, mv in data[sc_key].items():
            assert mv["num_samples"] == 43800, f"{sc_key}/{mk}: N={mv['num_samples']}"
            assert mv["num_real"] == 7300 and mv["num_ai"] == 36500
    return data


def fpct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def fauc(v: float) -> str:
    return f"{v:.4f}"


def fdpct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    arrow = "▲" if v > 1e-4 else ("▼" if v < -1e-4 else "•")
    return f"{arrow} {sign}{v * 100.0:.2f}%"


def fdauc(v: float) -> str:
    sign = "+" if v >= 0 else ""
    arrow = "▲" if v > 5e-5 else ("▼" if v < -5e-5 else "•")
    return f"{arrow} {sign}{v:.4f}"


def build_markdown(data: Dict[str, Dict[str, Dict[str, Any]]]) -> str:
    lines: List[str] = []
    lines.append("## Bảng 1.5 — Đối sánh 1-đối-1 với SOTA: `★ Fusion Gated Calibrated` vs. `SPAI` (CVPR 2025 Pretrained) trên Defactify (`43,800` ảnh)")
    lines.append("")
    lines.append(
        "> **Giao thức công bằng:** So sánh trực diện trên cùng toàn bộ **`43,800` ảnh Test Defactify** (`7,300` ảnh thật `MS_COCO` + `5 × 7,300` ảnh AI), cùng hàm nén JPEG in-memory (`Q=70`, `Q=50`) và cùng hàm đo `metrics.py`. "
        "`★ Fusion Gated Calibrated` sử dụng trọng số `checkpoints_2/` (`Stage B+C`: 3 nhánh `Spatial + CLIP + Spectral 4-ch Radial` với Dual-Mode Calibration $\\tau^*=-5.2863, T^*=2.5364$); `SPAI` dùng checkpoint tiền huấn luyện `spai.pth` (CVPR 2025). "
        "Các cột `AP` (`Known/Unseen/All-5`) là Balanced `1:1` PR-AUC trung bình theo bộ sinh."
    )
    lines.append("")

    # Table 1.5a: Overall across Clean, Q=70, Q=50 + Drop Clean->Q50
    lines.append("### Bảng 1.5a — Đối sánh Tổng hợp Toàn cục & Độ bền Nén JPEG (`Clean`, `JPEG Q=70`, `JPEG Q=50`)")
    lines.append("")
    lines.append(
        "| Kịch bản | Mô hình | Known AUC | **Unseen AUC** | **All-5 AUC** | Unseen AP | All-5 AP | "
        "**Real ACC** *(TNR)* | Known Fake ACC | **Unseen Fake ACC** | **Unseen Bal-ACC** | **All-5 Bal-ACC** | **Overall Macro-F1** |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for sc_key, sc_label in SCENARIOS:
        cal = data[sc_key]["fusion_gated_calibrated"]
        sp = data[sc_key]["spai_pretrained"]
        lines.append(
            f"| **{sc_label}** | **★ Fusion Gated Calibrated** | `{fauc(cal['known_auc'])}` | **`{fauc(cal['unseen_auc'])}`** | "
            f"**`{fauc(cal['all5_auc'])}`** | `{fauc(cal['unseen_ap'])}` | `{fauc(cal['all5_ap'])}` | `{fpct(cal['real_acc'])}` | "
            f"`{fpct(cal['known_fake_acc'])}` | **`{fpct(cal['unseen_fake_acc'])}`** | **`{fpct(cal['unseen_bal_acc'])}`** | "
            f"**`{fpct(cal['all5_bal_acc'])}`** | **`{fpct(cal['overall_macro_f1'])}`** |"
        )
        lines.append(
            f"| {sc_label} | SPAI (CVPR 2025 Pretrained) | `{fauc(sp['known_auc'])}` | `{fauc(sp['unseen_auc'])}` | "
            f"`{fauc(sp['all5_auc'])}` | `{fauc(sp['unseen_ap'])}` | `{fauc(sp['all5_ap'])}` | `{fpct(sp['real_acc'])}` | "
            f"`{fpct(sp['known_fake_acc'])}` | `{fpct(sp['unseen_fake_acc'])}` | `{fpct(sp['unseen_bal_acc'])}` | "
            f"`{fpct(sp['all5_bal_acc'])}` | `{fpct(sp['overall_macro_f1'])}` |"
        )
        lines.append(
            f"| *{sc_label}* | *Δ (Calibrated − SPAI)* | `{fdauc(cal['known_auc'] - sp['known_auc'])}` | **`{fdauc(cal['unseen_auc'] - sp['unseen_auc'])}`** | "
            f"**`{fdauc(cal['all5_auc'] - sp['all5_auc'])}`** | `{fdauc(cal['unseen_ap'] - sp['unseen_ap'])}` | `{fdauc(cal['all5_ap'] - sp['all5_ap'])}` | "
            f"`{fdpct(cal['real_acc'] - sp['real_acc'])}` | `{fdpct(cal['known_fake_acc'] - sp['known_fake_acc'])}` | "
            f"**`{fdpct(cal['unseen_fake_acc'] - sp['unseen_fake_acc'])}`** | **`{fdpct(cal['unseen_bal_acc'] - sp['unseen_bal_acc'])}`** | "
            f"**`{fdpct(cal['all5_bal_acc'] - sp['all5_bal_acc'])}`** | **`{fdpct(cal['overall_macro_f1'] - sp['overall_macro_f1'])}`** |"
        )

    # Degradation summary rows Clean -> Q=50
    cal_c, cal_50 = data["clean"]["fusion_gated_calibrated"], data["jpeg_50"]["fusion_gated_calibrated"]
    sp_c, sp_50 = data["clean"]["spai_pretrained"], data["jpeg_50"]["spai_pretrained"]
    lines.append(
        f"| *Suy giảm Clean→Q50* | **★ Fusion Gated Calibrated** | `{fdauc(cal_50['known_auc'] - cal_c['known_auc'])}` | "
        f"`{fdauc(cal_50['unseen_auc'] - cal_c['unseen_auc'])}` | `{fdauc(cal_50['all5_auc'] - cal_c['all5_auc'])}` | "
        f"`{fdauc(cal_50['unseen_ap'] - cal_c['unseen_ap'])}` | `{fdauc(cal_50['all5_ap'] - cal_c['all5_ap'])}` | "
        f"`{fdpct(cal_50['real_acc'] - cal_c['real_acc'])}` | `{fdpct(cal_50['known_fake_acc'] - cal_c['known_fake_acc'])}` | "
        f"`{fdpct(cal_50['unseen_fake_acc'] - cal_c['unseen_fake_acc'])}` | `{fdpct(cal_50['unseen_bal_acc'] - cal_c['unseen_bal_acc'])}` | "
        f"`{fdpct(cal_50['all5_bal_acc'] - cal_c['all5_bal_acc'])}` | `{fdpct(cal_50['overall_macro_f1'] - cal_c['overall_macro_f1'])}` |"
    )
    lines.append(
        f"| *Suy giảm Clean→Q50* | SPAI (CVPR 2025 Pretrained) | `{fdauc(sp_50['known_auc'] - sp_c['known_auc'])}` | "
        f"`{fdauc(sp_50['unseen_auc'] - sp_c['unseen_auc'])}` | `{fdauc(sp_50['all5_auc'] - sp_c['all5_auc'])}` | "
        f"`{fdauc(sp_50['unseen_ap'] - sp_c['unseen_ap'])}` | `{fdauc(sp_50['all5_ap'] - sp_c['all5_ap'])}` | "
        f"`{fdpct(sp_50['real_acc'] - sp_c['real_acc'])}` | `{fdpct(sp_50['known_fake_acc'] - sp_c['known_fake_acc'])}` | "
        f"`{fdpct(sp_50['unseen_fake_acc'] - sp_c['unseen_fake_acc'])}` | `{fdpct(sp_50['unseen_bal_acc'] - sp_c['unseen_bal_acc'])}` | "
        f"`{fdpct(sp_50['all5_bal_acc'] - sp_c['all5_bal_acc'])}` | `{fdpct(sp_50['overall_macro_f1'] - sp_c['overall_macro_f1'])}` |"
    )
    lines.append("")

    # Table 1.5b: Per-generator Clean Test full metrics
    lines.append("### Bảng 1.5b — Phân rã 5 Bộ sinh trên `Clean Test` (`7,300` Thật vs. `7,300` AI mỗi bộ sinh)")
    lines.append("")
    lines.append(
        "> `Real ACC` trên `MS_COCO` (`7,300` ảnh): `★ Calibrated = 97.92%` (`FPR = 2.08%`) vs. `SPAI = 87.26%` (`FPR = 12.74%`, chênh `▲ +10.66%`)."
    )
    lines.append("")
    lines.append(
        "| Bộ sinh (Nhóm) | ★ Calibrated<br>`AUC / AP` | SPAI<br>`AUC / AP` | Δ `AUC / AP` | "
        "★ Calibrated<br>`Bal / Fake / F1` | SPAI<br>`Bal / Fake / F1` | **Δ `Bal / Fake / F1`** |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for g_key, g_short, g_split in GENERATORS:
        cg = cal_c["per_generator"][g_key]
        sg = sp_c["per_generator"][g_key]
        lines.append(
            f"| **{g_short}** *({g_split})* | `{fauc(cg['auc'])}` / `{fauc(cg['ap'])}` | `{fauc(sg['auc'])}` / `{fauc(sg['ap'])}` | "
            f"`{fdauc(cg['auc'] - sg['auc'])}` / `{fdauc(cg['ap'] - sg['ap'])}` | "
            f"`{fpct(cg['bal_acc'])}` / `{fpct(cg['fake_acc'])}` / `{fpct(cg['macro_f1'])}` | "
            f"`{fpct(sg['bal_acc'])}` / `{fpct(sg['fake_acc'])}` / `{fpct(sg['macro_f1'])}` | "
            f"**`{fdpct(cg['bal_acc'] - sg['bal_acc'])}` / `{fdpct(cg['fake_acc'] - sg['fake_acc'])}` / `{fdpct(cg['macro_f1'] - sg['macro_f1'])}`** |"
        )
    lines.append("")

    # Table 1.5c: Per-generator under JPEG Q=70 & JPEG Q=50
    lines.append("### Bảng 1.5c — Phân rã 5 Bộ sinh dưới Nén `JPEG Q=70` và `JPEG Q=50`")
    lines.append("")
    lines.append(
        "> `Real ACC`: tại `Q=70` là `99.01%` (`Calibrated`) vs. `91.21%` (`SPAI`); tại `Q=50` là `99.25%` (`Calibrated`) vs. `85.92%` (`SPAI`)."
    )
    lines.append("")
    lines.append(
        "| Bộ sinh (Nhóm) | `Q=70` ★ Calibrated<br>`AUC / Bal / Fake / F1` | `Q=70` SPAI<br>`AUC / Bal / Fake / F1` | `Q=70` Δ<br>`AUC / Bal` | "
        "`Q=50` ★ Calibrated<br>`AUC / Bal / Fake / F1` | `Q=50` SPAI<br>`AUC / Bal / Fake / F1` | **`Q=50` Δ**<br>`AUC / Bal` |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    cal_70, sp_70 = data["jpeg_70"]["fusion_gated_calibrated"], data["jpeg_70"]["spai_pretrained"]
    for g_key, g_short, g_split in GENERATORS:
        c7, s7 = cal_70["per_generator"][g_key], sp_70["per_generator"][g_key]
        c5, s5 = cal_50["per_generator"][g_key], sp_50["per_generator"][g_key]
        lines.append(
            f"| **{g_short}** *({g_split})* | "
            f"`{fauc(c7['auc'])}` / `{fpct(c7['bal_acc'])}` / `{fpct(c7['fake_acc'])}` / `{fpct(c7['macro_f1'])}` | "
            f"`{fauc(s7['auc'])}` / `{fpct(s7['bal_acc'])}` / `{fpct(s7['fake_acc'])}` / `{fpct(s7['macro_f1'])}` | "
            f"`{fdauc(c7['auc'] - s7['auc'])}` / `{fdpct(c7['bal_acc'] - s7['bal_acc'])}` | "
            f"`{fauc(c5['auc'])}` / `{fpct(c5['bal_acc'])}` / `{fpct(c5['fake_acc'])}` / `{fpct(c5['macro_f1'])}` | "
            f"`{fauc(s5['auc'])}` / `{fpct(s5['bal_acc'])}` / `{fpct(s5['fake_acc'])}` / `{fpct(s5['macro_f1'])}` | "
            f"**`{fdauc(c5['auc'] - s5['auc'])}` / `{fdpct(c5['bal_acc'] - s5['bal_acc'])}`** |"
        )
    lines.append("")
    return "\n".join(lines)


def write_csvs(data: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    overall_cols = [
        "scenario",
        "model_key",
        "model_name",
        "num_real",
        "num_ai",
        "num_samples",
        "known_auc",
        "known_ap",
        "known_bal_acc",
        "known_fake_acc",
        "known_macro_f1",
        "unseen_auc",
        "unseen_ap",
        "unseen_bal_acc",
        "unseen_fake_acc",
        "unseen_macro_f1",
        "all5_auc",
        "all5_ap",
        "all5_bal_acc",
        "all5_fake_acc",
        "all5_macro_f1",
        "real_acc",
        "real_fpr",
        "overall_auc",
        "overall_ap",
        "overall_acc",
        "overall_bal_acc",
        "overall_fake_acc",
        "overall_precision",
        "overall_f1_fake",
        "overall_f1_real",
        "overall_macro_f1",
    ]
    model_labels = [
        ("fusion_gated_calibrated", "★ Fusion Gated Calibrated (τ*, T*)"),
        ("spai_pretrained", "SPAI (CVPR 2025 Pretrained)"),
        ("fusion_gated_safe", "★ Fusion Gated Safe (τ=0, T*) [Tham khảo]"),
    ]
    with open(OUT_DIR / "table_1_5a_overall_spai_vs_calibrated.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=overall_cols)
        w.writeheader()
        for sc_key, sc_label in SCENARIOS:
            for m_key, m_label in model_labels:
                row = {k: data[sc_key][m_key][k] for k in overall_cols if k not in ("scenario", "model_key", "model_name")}
                row["scenario"] = sc_key
                row["model_key"] = m_key
                row["model_name"] = m_label
                w.writerow(row)
            cal = data[sc_key]["fusion_gated_calibrated"]
            sp = data[sc_key]["spai_pretrained"]
            delta_row: Dict[str, Any] = {
                "scenario": sc_key,
                "model_key": "delta_calibrated_minus_spai",
                "model_name": "Δ (Calibrated − SPAI)",
                "num_real": 7300,
                "num_ai": 36500,
                "num_samples": 43800,
            }
            for k in overall_cols:
                if k not in delta_row:
                    delta_row[k] = float(cal[k]) - float(sp[k])
            w.writerow(delta_row)

    pg_cols = [
        "scenario",
        "generator_key",
        "generator_name",
        "split_group",
        "model_key",
        "auc",
        "ap",
        "bal_acc",
        "fake_acc",
        "real_acc",
        "precision",
        "f1_fake",
        "f1_real",
        "macro_f1",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    with open(OUT_DIR / "table_1_5b_per_generator_spai_vs_calibrated.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pg_cols)
        w.writeheader()
        for sc_key, _ in SCENARIOS:
            for g_key, g_short, g_split in GENERATORS:
                for m_key, _ in model_labels:
                    gm = data[sc_key][m_key]["per_generator"][g_key]
                    row = {"scenario": sc_key, "generator_key": g_key, "generator_name": g_short, "split_group": g_split, "model_key": m_key}
                    row.update(gm)
                    w.writerow(row)


def update_all_chapter4_markdown(md_1_5: str) -> None:
    """Chèn/cập nhật mục Bảng 1.5 ở cuối ALL_CHAPTER4_TABLES.md mà không phá hủy Bảng 1.1-1.4."""
    master_path = OUT_DIR / "ALL_CHAPTER4_TABLES.md"
    if not master_path.exists():
        master_path.write_text(md_1_5, encoding="utf-8")
        return
    text = master_path.read_text(encoding="utf-8")
    old_h1 = "# TỔNG HỢP BẢNG THỰC NGHIỆM NỘI BỘ HỆ THỐNG 3 NHÁNH — CHƯƠNG 4"
    new_h1 = "# TỔNG HỢP BẢNG THỰC NGHIỆM CHƯƠNG 4 (NỘI BỘ HỆ THỐNG 3 NHÁNH & ĐỐI SÁNH SOTA SPAI)"
    if text.startswith(old_h1):
        text = new_h1 + text[len(old_h1):]
    marker = "\n---\n\n## Bảng 1.5"
    idx = text.find(marker)
    if idx != -1:
        base = text[:idx].rstrip()
    else:
        idx2 = text.find("## Bảng 1.5")
        base = text[:idx2].rstrip() if idx2 != -1 else text.rstrip()
    new_text = base + "\n\n---\n\n" + md_1_5.strip() + "\n"
    master_path.write_text(new_text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_scenarios()
    md = build_markdown(data)
    md_path = OUT_DIR / "table_1_5_spai_vs_calibrated.md"
    md_path.write_text(md, encoding="utf-8")
    write_csvs(data)
    update_all_chapter4_markdown(md)
    print(f"Da xuat thanh cong Bang 1.5 tai: {md_path}", flush=True)
    print(f"Da cap nhat file tong hop: {OUT_DIR / 'ALL_CHAPTER4_TABLES.md'}", flush=True)


if __name__ == "__main__":
    main()
