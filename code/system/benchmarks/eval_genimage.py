# -*- coding: utf-8 -*-
"""
code/system/benchmarks/eval_genimage.py

Bước 3 — Cross-Dataset Benchmark 1: GenImage (8 bộ sinh + ImageNet Real — Zero-Shot).
Tập trung 100% đánh giá nội bộ hệ thống 3 nhánh của đồ án (KHÔNG đánh giá SPAI):
  - Đối chứng trực diện Single-Pass Dual-Profile:
      + Stage A   (`checkpoints/`   — Không Augmentation, FFT 1-kênh Raw)
      + Stage B+C (`checkpoints_2/` — Có Augmentation + FFT 4-kênh YCbCr Residual + Hann + Radial)
  - Đầy đủ 13 cấu hình (3 nhánh đơn Head, 3 Ablation đơn MLP, 3 Ablation 2 nhánh,
    Fusion Baseline, Fusion Dropout, ★ Fusion Gated Safe, ★ Fusion Gated Calibrated).

Đặc điểm kỹ thuật:
  - Dùng chung nhánh CLIP đóng băng chạy DUY NHẤT 1 lần/ảnh cho cả Stage A và Stage B+C.
  - Chuẩn tiền xử lý `CommonProcess(mode='eval')` + `EfficientNetPreprocessor` + `CLIPPreprocessor` + `FFTPreprocessor`.
  - Dùng FP16 (hoặc FP32 qua `--fp32`) cho Stage 1 (giữ độ chính xác định trị cao hơn bfloat16) và FP32 tuyệt đối cho Stage 2.
  - Tính đầy đủ 6 chỉ số cốt lõi cho từng bộ sinh trong 8 bộ sinh GenImage (cặp 1:1 với ImageNet Real)
    và trung bình Macro-8 / Pooled Overall:
    `ROC-AUC`, `AP (PR-AUC)`, `Balanced ACC`, `Real ACC (TNR)`, `Fake ACC (Recall)`, `Macro-F1`.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HOME", r"D:\nam_4\DATN\dataset\_hf_cache")

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = CURRENT_DIR.parent
CODE_DIR = SYSTEM_DIR.parent

BRANCH_DIR = SYSTEM_DIR / "branch"
TRAIN_DIR = SYSTEM_DIR / "train"
PREPROC_DIR = CODE_DIR / "pre_processing" / "pre_processing_all_and_branchs"

for _p in (str(SYSTEM_DIR), str(BRANCH_DIR), str(TRAIN_DIR), str(PREPROC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pre_processing_for_all import CommonProcess
from pre_processing_EfficientNet import EfficientNetPreprocessor
from pre_processing_CLIP import CLIPPreprocessor
from pre_processing_FFT import FFTPreprocessor
from EfficientNet import SpatialBranch
from CLIP import SemanticBranch
from FFT import SpectralBranch
from Fusion_mlp import FusionMLP
from metrics import compute_binary_metrics

DEFAULT_GENIMAGE_DIR = Path(r"D:\nam_4\DATN\dataset\GenImage_eval")
DEFAULT_STAGE_A_DIR = SYSTEM_DIR / "checkpoints"
DEFAULT_STAGE_BC_DIR = SYSTEM_DIR / "checkpoints_2"
DEFAULT_OUT_DIR = SYSTEM_DIR / "reports" / "genimage_benchmark"

SUBSET_ORDER: List[str] = [
    "Midjourney",
    "SD_v1.4",
    "SD_v1.5",
    "ADM",
    "GLIDE",
    "Wukong",
    "VQDM",
    "BigGAN",
]

MODEL_ORDER: List[Tuple[str, str, str]] = [
    ("spatial_branch_head", "Spatial (EfficientNet-B0 Head)", "Spatial 1280-D (Linear)"),
    ("semantic_probe", "Semantic (CLIP ViT-B/16 Probe)", "CLIP 512-D (Linear)"),
    ("spectral_branch_head", "Spectral (FFT CNN Head)", "FFT 256-D (Linear)"),
    ("ablation_spatial", "Ablation: Spatial (MLP)", "Spatial 1280-D"),
    ("ablation_semantic", "Ablation: Semantic CLIP (MLP)", "CLIP 512-D"),
    ("ablation_spectral", "Ablation: Spectral FFT (MLP)", "FFT 256-D"),
    ("ablation_spatial_semantic", "Ablation: Spatial + CLIP", "Spa + CLIP (1792-D)"),
    ("ablation_spatial_spectral", "Ablation: Spatial + FFT", "Spa + FFT (1536-D)"),
    ("ablation_semantic_spectral", "Ablation: CLIP + FFT", "CLIP + FFT (768-D)"),
    ("fusion_baseline", "Fusion Baseline (p=0.0)", "3 nhánh (2048-D)"),
    ("fusion_branch_dropout", "Fusion Dropout (p=0.15)", "3 nhánh (2048-D)"),
    ("fusion_gated_safe", "★ Fusion Gated Safe (τ=0, T*)", "3 nhánh + Gate"),
    ("fusion_gated_calibrated", "★ Fusion Gated Calibrated (τ*, T*)", "3 nhánh + Gate"),
]

ALL_MODEL_KEYS: List[str] = [m[0] for m in MODEL_ORDER]


def save_json_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class DualProfileGenImageDataset(Dataset):
    """Đọc mỗi ảnh GenImage 1 lần -> xuất tensor cho Spatial, CLIP, FFT Stage A (1ch) và FFT Stage B+C (4ch)."""

    def __init__(
        self,
        filepaths: Sequence[Path],
        fft_a_cfg: Mapping[str, Any],
        fft_bc_cfg: Mapping[str, Any],
    ) -> None:
        self.filepaths = [Path(p) for p in filepaths]
        self.common = CommonProcess(mode="eval")
        self.prep_spatial = EfficientNetPreprocessor(view_mode="native", normalize=True)
        self.prep_semantic = CLIPPreprocessor(image_size=224, normalize=True)
        self.prep_fft_a = FFTPreprocessor(
            mode=str(fft_a_cfg["fft_mode"]),
            use_hann=bool(fft_a_cfg["fft_use_hann"]),
            remove_dc=bool(fft_a_cfg["fft_remove_dc"]),
            normalize=True,
        )
        self.prep_fft_bc = FFTPreprocessor(
            mode=str(fft_bc_cfg["fft_mode"]),
            use_hann=bool(fft_bc_cfg["fft_use_hann"]),
            remove_dc=bool(fft_bc_cfg["fft_remove_dc"]),
            normalize=True,
        )

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        common_out = self.common(self.filepaths[idx])
        return (
            idx,
            self.prep_spatial(common_out),
            self.prep_semantic(common_out),
            self.prep_fft_a(common_out),
            self.prep_fft_bc(common_out),
        )


def _load_fusion(ckpt_path: Path, default_branches: Tuple[str, ...], device: torch.device) -> FusionMLP:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) or {}
    m_cfg = cfg.get("model_config", cfg) or {}
    model = FusionMLP(
        active_branches=tuple(m_cfg.get("active_branches", default_branches)),
        hidden_dims=tuple(m_cfg.get("hidden_dims", (512, 128))),
        hidden_dropouts=tuple(m_cfg.get("hidden_dropouts", (0.3, 0.2))),
        branch_dropout_p=float(m_cfg.get("branch_dropout_p", 0.0)),
        spatial_dropout_p=m_cfg.get("spatial_dropout_p", None),
        min_active_branches=int(m_cfg.get("min_active_branches", 2)),
        balance_branch_energy=bool(m_cfg.get("balance_branch_energy", False)),
        energy_reference_dim=float(m_cfg.get("energy_reference_dim", 512.0)),
        use_adaptive_gating=bool(m_cfg.get("use_adaptive_gating", False)),
        gate_hidden_dim=int(m_cfg.get("gate_hidden_dim", 64)),
        gate_dropout=float(m_cfg.get("gate_dropout", 0.2)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_profile_bundle(ckpt_dir: Path, device: torch.device, shared_semantic: SemanticBranch) -> Dict[str, Any]:
    spatial = SpatialBranch(pretrained=False, dropout=0.2)
    s_ckpt = torch.load(ckpt_dir / "spatial_baseline" / "best_spatial.pth", map_location="cpu", weights_only=False)
    spatial.load_state_dict(s_ckpt["model_state_dict"], strict=True)
    spatial.to(device).eval()
    for p in spatial.parameters():
        p.requires_grad_(False)

    f_ckpt = torch.load(ckpt_dir / "spectral_baseline" / "best_spectral.pth", map_location="cpu", weights_only=False)
    spec_arch = SpectralBranch.infer_arch_from_checkpoint(f_ckpt)
    spectral = SpectralBranch(
        dropout=spec_arch["dropout"],
        in_channels=spec_arch["in_channels"],
        use_radius_coord=spec_arch["use_radius_coord"],
        use_radial_head=spec_arch["use_radial_head"],
        num_radial_bins=spec_arch["num_radial_bins"],
    )
    spectral.load_state_dict(f_ckpt["model_state_dict"], strict=True)
    spectral.to(device).eval()
    for p in spectral.parameters():
        p.requires_grad_(False)

    s2 = ckpt_dir / "stage2"
    stage2: Dict[str, Tuple[Tuple[str, ...], FusionMLP]] = {
        "fusion_baseline": (("spatial", "semantic", "spectral"), _load_fusion(s2 / "fusion_baseline" / "best_fusion.pth", ("spatial", "semantic", "spectral"), device)),
        "fusion_branch_dropout": (("spatial", "semantic", "spectral"), _load_fusion(s2 / "branch_dropout" / "best_fusion_dropout.pth", ("spatial", "semantic", "spectral"), device)),
        "fusion_gated": (("spatial", "semantic", "spectral"), _load_fusion(s2 / "gated_fusion" / "best_fusion_gated.pth", ("spatial", "semantic", "spectral"), device)),
        "ablation_spatial": (("spatial",), _load_fusion(s2 / "ablation" / "spatial" / "best_spatial.pth", ("spatial",), device)),
        "ablation_semantic": (("semantic",), _load_fusion(s2 / "ablation" / "semantic" / "best_semantic.pth", ("semantic",), device)),
        "ablation_spectral": (("spectral",), _load_fusion(s2 / "ablation" / "spectral" / "best_spectral.pth", ("spectral",), device)),
        "ablation_spatial_semantic": (("spatial", "semantic"), _load_fusion(s2 / "ablation" / "spatial_semantic" / "best_spatial_semantic.pth", ("spatial", "semantic"), device)),
        "ablation_spatial_spectral": (("spatial", "spectral"), _load_fusion(s2 / "ablation" / "spatial_spectral" / "best_spatial_spectral.pth", ("spatial", "spectral"), device)),
        "ablation_semantic_spectral": (("semantic", "spectral"), _load_fusion(s2 / "ablation" / "semantic_spectral" / "best_semantic_spectral.pth", ("semantic", "spectral"), device)),
    }
    return {
        "ckpt_dir": str(ckpt_dir),
        "spatial": spatial,
        "semantic": shared_semantic,
        "spectral": spectral,
        "spectral_arch": spec_arch,
        "stage2": stage2,
    }


def _run_stage2_into(
    bundle: Mapping[str, Any],
    f_sp: torch.Tensor,
    f_se: torch.Tensor,
    f_ff: torch.Tensor,
    z_sp: torch.Tensor,
    z_se: torch.Tensor,
    z_ff: torch.Tensor,
    store: Dict[str, np.ndarray],
    idx_np: np.ndarray,
) -> None:
    store["spatial_branch_head"][idx_np] = z_sp.float().cpu().numpy()
    store["semantic_probe"][idx_np] = z_se.float().cpu().numpy()
    store["spectral_branch_head"][idx_np] = z_ff.float().cpu().numpy()

    feats = {"spatial": f_sp.float(), "semantic": f_se.float(), "spectral": f_ff.float()}
    for m_name, (brs, mdl) in bundle["stage2"].items():
        sub_inp = {b: feats[b] for b in brs}
        if m_name == "fusion_gated":
            fg = mdl.forward_with_gate_weights(sub_inp)
            raw_z = fg["raw_logit"].float().view(-1)
            t_val = float(fg.get("temperature", 1.0))
            bench_tau = float(fg.get("benchmark_logit_shift", 0.0))
            if abs(bench_tau) < 1e-12 and abs(float(fg.get("logit_shift", 0.0))) > 1e-12:
                bench_tau = float(fg["logit_shift"])
            store["fusion_gated_safe"][idx_np] = fg["t_scaled_logit"].float().view(-1).cpu().numpy()
            store["fusion_gated_calibrated"][idx_np] = ((raw_z - bench_tau) / t_val).cpu().numpy()
        else:
            store[m_name][idx_np] = mdl(sub_inp).float().view(-1).cpu().numpy()


def compute_manifest_sig(df: pd.DataFrame) -> str:
    import hashlib
    h = hashlib.sha256()
    for s in df["relpath"].astype(str).tolist():
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def run_dual_profile_eval(
    df: pd.DataFrame,
    data_dir: Path,
    stage_a_dir: Path,
    stage_bc_dir: Path,
    cache_path: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_fp32: bool,
    force: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    n = len(df)
    sig = compute_manifest_sig(df)

    if cache_path.is_file() and not force:
        with np.load(cache_path, allow_pickle=False) as z:
            saved_sig = str(z["manifest_sig"].item()) if "manifest_sig" in z else ""
            if int(z["num_samples"]) == n and saved_sig == sig:
                print(f"[GENIMAGE DUAL-PROFILE] Nap ket qua tu cache {cache_path.name} ({n:,} mau, sig={sig}).", flush=True)
                preds_a = {k: z[f"a__{k}"].astype(np.float64) for k in ALL_MODEL_KEYS}
                preds_bc = {k: z[f"bc__{k}"].astype(np.float64) for k in ALL_MODEL_KEYS}
                return preds_a, preds_bc

    shared_semantic = SemanticBranch(model_name="ViT-B-16", pretrained="openai", dropout=0.0, l2_normalize=True)
    sem_ckpt = torch.load(stage_bc_dir / "semantic_baseline" / "best_semantic.pth", map_location="cpu", weights_only=False)
    missing, unexpected = shared_semantic.load_state_dict(sem_ckpt["model_state_dict"], strict=False)
    assert len(unexpected) == 0 and all(k.startswith("visual.") for k in missing)
    shared_semantic.to(device).eval()
    for p in shared_semantic.parameters():
        p.requires_grad_(False)

    bundle_a = load_profile_bundle(stage_a_dir, device, shared_semantic)
    bundle_bc = load_profile_bundle(stage_bc_dir, device, shared_semantic)

    paths = [data_dir / p for p in df["relpath"].astype(str)]
    ds = DualProfileGenImageDataset(paths, bundle_a["spectral_arch"], bundle_bc["spectral_arch"])
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    logits_a = {k: np.empty(n, dtype=np.float64) for k in ALL_MODEL_KEYS}
    logits_bc = {k: np.empty(n, dtype=np.float64) for k in ALL_MODEL_KEYS}

    use_amp = (device.type == "cuda") and (not use_fp32)
    amp_dtype = torch.float16  # 10-bit mantissa: chinh xac hon bfloat16 ma van tan dung Tensor Core

    t0 = time.perf_counter()
    done = 0
    precision_tag = "FP32" if not use_amp else "AMP-FP16 (Stage1) + FP32 (Stage2)"
    print(f"[GENIMAGE DUAL-PROFILE] Bat dau suy luan {n:,} anh | Batch={batch_size} | {precision_tag}", flush=True)

    with torch.inference_mode():
        for step, (idxs, t_spa, t_sem, t_fft_a, t_fft_bc) in enumerate(loader, start=1):
            idx_np = idxs.numpy()
            t_spa = t_spa.to(device, non_blocking=True)
            t_sem = t_sem.to(device, non_blocking=True)
            t_fft_a = t_fft_a.to(device, non_blocking=True)
            t_fft_bc = t_fft_bc.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    f_sem = shared_semantic.forward_features(t_sem)
                    z_sem = shared_semantic.forward_head(f_sem).view(-1)

                    f_spa_a = bundle_a["spatial"].forward_features(t_spa)
                    z_spa_a = bundle_a["spatial"].classifier(f_spa_a).view(-1)
                    f_spe_a = bundle_a["spectral"].forward_features(t_fft_a)
                    z_spe_a = bundle_a["spectral"].classifier(f_spe_a).view(-1)

                    f_spa_bc = bundle_bc["spatial"].forward_features(t_spa)
                    z_spa_bc = bundle_bc["spatial"].classifier(f_spa_bc).view(-1)
                    f_spe_bc = bundle_bc["spectral"].forward_features(t_fft_bc)
                    z_spe_bc = bundle_bc["spectral"].classifier(f_spe_bc).view(-1)
            else:
                f_sem = shared_semantic.forward_features(t_sem)
                z_sem = shared_semantic.forward_head(f_sem).view(-1)

                f_spa_a = bundle_a["spatial"].forward_features(t_spa)
                z_spa_a = bundle_a["spatial"].classifier(f_spa_a).view(-1)
                f_spe_a = bundle_a["spectral"].forward_features(t_fft_a)
                z_spe_a = bundle_a["spectral"].classifier(f_spe_a).view(-1)

                f_spa_bc = bundle_bc["spatial"].forward_features(t_spa)
                z_spa_bc = bundle_bc["spatial"].classifier(f_spa_bc).view(-1)
                f_spe_bc = bundle_bc["spectral"].forward_features(t_fft_bc)
                z_spe_bc = bundle_bc["spectral"].classifier(f_spe_bc).view(-1)

            _run_stage2_into(bundle_a, f_spa_a, f_sem, f_spe_a, z_spa_a, z_sem, z_spe_a, logits_a, idx_np)
            _run_stage2_into(bundle_bc, f_spa_bc, f_sem, f_spe_bc, z_spa_bc, z_sem, z_spe_bc, logits_bc, idx_np)

            done += len(idx_np)
            if step % 30 == 0 or step == len(loader):
                dt = time.perf_counter() - t0
                spd = done / max(dt, 1e-6)
                vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
                print(
                    f"[DUAL-PROFILE] {done:>6,}/{n:,} ({100.0*done/n:5.1f}%) | "
                    f"Spd={spd:5.1f} img/s | Elapsed={dt/60.0:4.2f}m | VRAM={vram:.0f}MB",
                    flush=True,
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict: Dict[str, Any] = {"num_samples": np.int64(n), "manifest_sig": np.array(sig)}
    for k in ALL_MODEL_KEYS:
        save_dict[f"a__{k}"] = logits_a[k]
        save_dict[f"bc__{k}"] = logits_bc[k]
    tmp_npz = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **save_dict)
    os.replace(tmp_npz, cache_path)
    return logits_a, logits_bc


def compute_cm_extra(m: Mapping[str, Any]) -> Dict[str, float]:
    tp, fp, tn, fn = int(m["tp"]), int(m["fp"]), int(m["tn"]), int(m["fn"])
    real_acc = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    fake_acc = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1_ai = (2 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_real = (2 * tn) / float(2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return {
        "auc": float(m["auc"]),
        "ap": float(m["ap"]),
        "bal_acc": float(m["balanced_acc"]),
        "acc": float(m["acc"]),
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "macro_f1": 0.5 * (f1_ai + f1_real),
        "f1_ai": f1_ai,
        "f1_real": f1_real,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def fpct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def fauc(v: float) -> str:
    return f"{v:.4f}"


def fdpct(v: float) -> str:
    if abs(v) < 1e-4:
        return "0.00%"
    return f"{'▲ +' if v > 0 else '▼ '}{v * 100.0:.2f}%"


def fdauc(v: float) -> str:
    if abs(v) < 5e-5:
        return "0.0000"
    return f"{'▲ +' if v > 0 else '▼ '}{v:.4f}"


def evaluate_profile(df: pd.DataFrame, preds: Mapping[str, np.ndarray], present_subsets: Sequence[str]) -> Dict[str, Any]:
    y = df["label"].to_numpy(dtype=np.float64)
    subsets = df["subset"].astype(str).to_numpy()
    out: Dict[str, Any] = {}
    for m_key, m_name, m_comp in MODEL_ORDER:
        logits = preds[m_key]
        pooled = compute_cm_extra(compute_binary_metrics(y, logits, from_logits=True))
        per_sub: Dict[str, Dict[str, float]] = {}
        for sub in present_subsets:
            mask = subsets == sub
            per_sub[sub] = compute_cm_extra(compute_binary_metrics(y[mask], logits[mask], from_logits=True))
        macro8 = {
            k: float(np.mean([per_sub[s][k] for s in present_subsets]))
            for k in ("auc", "ap", "bal_acc", "acc", "real_acc", "fake_acc", "macro_f1")
        }
        out[m_key] = {
            "model_name": m_name,
            "components": m_comp,
            "pooled_overall": pooled,
            "macro_avg_8": macro8,
            "per_subset": per_sub,
        }
    return out


def export_reports(
    df: pd.DataFrame,
    preds_a: Mapping[str, np.ndarray],
    preds_bc: Mapping[str, np.ndarray],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets_arr = df["subset"].astype(str).to_numpy()
    present_subsets = [s for s in SUBSET_ORDER if (subsets_arr == s).sum() > 0]

    eval_a = evaluate_profile(df, preds_a, present_subsets)
    eval_bc = evaluate_profile(df, preds_bc, present_subsets)

    # Thống kê số lớp ImageNet duy nhất trên nhánh AI của từng bộ sinh
    ai_class_counts: Dict[str, int] = {}
    if "orig_path" in df.columns:
        for sub in present_subsets:
            sub_ai = df[(df["subset"] == sub) & (df["label"] == 1)]["orig_path"].astype(str)
            cids = set()
            for op in sub_ai:
                parts = Path(op).name.split("_")
                cids.add(parts[4] if (sub in ("VQDM", "GLIDE") and len(parts) >= 5) else parts[0])
            ai_class_counts[sub] = len(cids)

    full_json = {
        "benchmark": "GenImage (nebula/GenImage-arrow data/test — Zero-Shot, He thong 3 nhanh)",
        "num_samples": int(len(df)),
        "subsets": present_subsets,
        "ai_unique_imagenet_classes": ai_class_counts,
        "stage_a": eval_a,
        "stage_bc": eval_bc,
    }
    save_json_atomic(full_json, out_dir / "genimage_metrics.json")

    # 1. CSV đầy đủ cho cả Stage A và Stage B+C
    csv_cols = [
        "stage", "model_key", "model_name", "components", "subset",
        "auc", "ap", "bal_acc", "acc", "real_acc", "fake_acc", "macro_f1",
        "f1_ai", "f1_real", "tp", "fp", "tn", "fn",
    ]
    with (out_dir / "table_3_1_genimage_full.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for stage_tag, ev in (("stage_a", eval_a), ("stage_bc", eval_bc)):
            for m_key, m_name, m_comp in MODEL_ORDER:
                entry = ev[m_key]
                for sub in present_subsets:
                    w.writerow({"stage": stage_tag, "model_key": m_key, "model_name": m_name, "components": m_comp, "subset": sub, **entry["per_subset"][sub]})
                w.writerow({"stage": stage_tag, "model_key": m_key, "model_name": m_name, "components": m_comp, "subset": "Macro_Avg_8", **entry["macro_avg_8"]})
                w.writerow({"stage": stage_tag, "model_key": m_key, "model_name": m_name, "components": m_comp, "subset": "Pooled_All", **entry["pooled_overall"]})

    # 2. Markdown Bảng 3.1a (Tổng hợp Stage A vs Stage B+C trên 13 mô hình) + Bảng 3.1b (Phân rã 8 bộ sinh của Stage B+C)
    lines: List[str] = []
    lines.append("## Bảng 3.1 — Đánh giá Cross-Dataset Benchmark 1: `GenImage` (`8` Bộ sinh + `ImageNet` Real — Zero-Shot)")
    lines.append("")
    cls_note = ""
    if ai_class_counts:
        min_c, max_c = min(ai_class_counts.values()), max(ai_class_counts.values())
        if min_c == max_c:
            cls_note = f" Độ phủ lớp ImageNet trên nhánh AI: đúng `{min_c:,}/1,000` lớp duy nhất cho cả {len(present_subsets)} bộ sinh (1 ảnh/lớp)."
        else:
            cls_note = f" Độ phủ lớp ImageNet trên nhánh AI: `{min_c:,}–{max_c:,}/1,000` lớp."
    lines.append(
        f"> **Giao thức đánh giá:** Toàn bộ hệ thống 3 nhánh (huấn luyện thuần trên Defactify, **không fine-tune trên GenImage**) "
        f"được đánh giá zero-shot trên **`{len(df):,}` ảnh** (`{len(present_subsets)}` bộ sinh × `1,000` ảnh thật `ImageNet` : `1,000` ảnh AI mỗi bộ sinh).{cls_note} "
        "Các chỉ số tổng hợp `Macro-8` là trung bình cộng đều trên 8 cặp `1:1` độc lập."
    )
    lines.append("")

    # Table 3.1a: Stage A -> Stage B+C summary across all 13 models
    lines.append("### Bảng 3.1a — Tổng hợp Hiệu năng Cross-Dataset `GenImage` & Đối chứng `Stage A` (`checkpoints/`) → `Stage B+C` (`checkpoints_2/`)")
    lines.append("")
    lines.append(
        "| Mô hình | Thành phần | **Macro-8 AUC**<br>(A → B+C / Δ) | **Macro-8 AP**<br>(A → B+C / Δ) | "
        "**Real ACC (`ImageNet`)**<br>(A → B+C / Δ) | **Fake ACC**<br>(A → B+C / Δ) | "
        "**Macro-8 Bal-ACC**<br>(A → B+C / Δ) | **Macro-8 Macro-F1**<br>(A → B+C / Δ) |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for m_key, m_name, m_comp in MODEL_ORDER:
        ma = eval_a[m_key]["macro_avg_8"]
        mb = eval_bc[m_key]["macro_avg_8"]
        is_best = m_key == "fusion_gated_calibrated"
        nm = f"**{m_name}**" if is_best else m_name
        lines.append(
            f"| {nm} | {m_comp} | "
            f"`{fauc(ma['auc'])}` → `{fauc(mb['auc'])}` (`{fdauc(mb['auc'] - ma['auc'])}`) | "
            f"`{fauc(ma['ap'])}` → `{fauc(mb['ap'])}` (`{fdauc(mb['ap'] - ma['ap'])}`) | "
            f"`{fpct(ma['real_acc'])}` → `{fpct(mb['real_acc'])}` (`{fdpct(mb['real_acc'] - ma['real_acc'])}`) | "
            f"`{fpct(ma['fake_acc'])}` → `{fpct(mb['fake_acc'])}` (`{fdpct(mb['fake_acc'] - ma['fake_acc'])}`) | "
            f"`{fpct(ma['bal_acc'])}` → `{fpct(mb['bal_acc'])}` (`{fdpct(mb['bal_acc'] - ma['bal_acc'])}`) | "
            f"`{fpct(ma['macro_f1'])}` → `{fpct(mb['macro_f1'])}` (`{fdpct(mb['macro_f1'] - ma['macro_f1'])}`) |"
        )
    lines.append("")

    # Table 3.1b: Per-generator breakdown (Stage B+C)
    lines.append("### Bảng 3.1b — Phân rã Chi tiết Theo 8 Bộ sinh `GenImage` (`Stage B+C` — `checkpoints_2/`)")
    lines.append("")
    lines.append("> Mỗi ô hiển thị **`ROC-AUC / Balanced ACC`** trên cặp `1:1` (`1,000` ảnh thật `ImageNet` vs. `1,000` ảnh AI của bộ sinh đó). Toàn bộ `AP`, `Real ACC`, `Fake ACC`, `Macro-F1` từng bộ sinh lưu tại `table_3_1_genimage_full.csv`.")
    lines.append("")
    hdr = "| Mô hình (`checkpoints_2/`) | " + " | ".join(present_subsets) + " | **Macro-8 (`AUC / AP / Bal / F1`)** |"
    sep = "| :--- | " + " | ".join([":---:" for _ in present_subsets]) + " | :---: |"
    lines.append(hdr)
    lines.append(sep)
    for m_key, m_name, _ in MODEL_ORDER:
        eb = eval_bc[m_key]
        is_best = m_key == "fusion_gated_calibrated"
        nm = f"**{m_name}**" if is_best else m_name
        cells = [f"`{fauc(eb['per_subset'][s]['auc'])}` / `{fpct(eb['per_subset'][s]['bal_acc'])}`" for s in present_subsets]
        m8 = eb["macro_avg_8"]
        macro_cell = f"**`{fauc(m8['auc'])}` / `{fauc(m8['ap'])}` / `{fpct(m8['bal_acc'])}` / `{fpct(m8['macro_f1'])}`**" if is_best else f"`{fauc(m8['auc'])}` / `{fauc(m8['ap'])}` / `{fpct(m8['bal_acc'])}` / `{fpct(m8['macro_f1'])}`"
        lines.append(f"| {nm} | " + " | ".join(cells) + f" | {macro_cell} |")
    lines.append("")

    md_path = out_dir / "table_3_1_genimage.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[GENIMAGE EVAL] Da xuat bao cao JSON/CSV/MD (Dual-Profile, 13 mo hinh, KHONG SPAI) tai: {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Danh gia Cross-Dataset GenImage cho He thong 3 nhanh (Stage A vs Stage B+C, KHONG SPAI)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_GENIMAGE_DIR)
    p.add_argument("--stage-a-dir", type=Path, default=DEFAULT_STAGE_A_DIR)
    p.add_argument("--stage-bc-dir", type=Path, default=DEFAULT_STAGE_BC_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--fp32", action="store_true", help="Chay toan bo FP32 thay vi AMP-FP16 cho Stage 1.")
    p.add_argument("--force", action="store_true", help="Chay lai tu dau, bo qua cache .npz.")
    args = p.parse_args()

    manifest = args.data_dir / "manifest.csv"
    assert manifest.is_file(), f"Khong tim thay {manifest}"
    df = pd.read_csv(manifest)
    print(f"[GENIMAGE] Nap manifest {manifest}: {len(df):,} anh | subsets={df['subset'].value_counts().to_dict()}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds_a, preds_bc = run_dual_profile_eval(
        df=df,
        data_dir=args.data_dir,
        stage_a_dir=args.stage_a_dir,
        stage_bc_dir=args.stage_bc_dir,
        cache_path=args.out_dir / "genimage_dual_profile_preds.npz",
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_fp32=args.fp32,
        force=args.force,
    )
    export_reports(df, preds_a, preds_bc, args.out_dir)


if __name__ == "__main__":
    main()
