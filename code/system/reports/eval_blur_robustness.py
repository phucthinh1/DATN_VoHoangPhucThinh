# -*- coding: utf-8 -*-
"""
code/system/reports/eval_blur_robustness.py
Đồ án tốt nghiệp: Phát hiện ảnh do AI sinh (Defactify Dataset)

BƯỚC 2 (Lựa chọn A): Thực nghiệm Độ bền Làm mờ Gaussian Blur (σ = 1, 2) trên FULL 43,800 ảnh Test
cho nội bộ Hệ thống 3 Nhánh — đối chứng trực diện:
  - `checkpoints/`   (Stage A — Huấn luyện thuần ảnh sạch, không Blur/JPEG/Resize-Jitter, FFT 1ch)
  - `checkpoints_2/` (Stage B+C — Huấn luyện có JPEG + Blur σ∈[0.3,1.2] + Resize-Jitter + FFT 4ch Radial)

Tối ưu tốc độ Single-Pass Dual-Profile (Không đụng chạm tới `checkpoints/` hay `checkpoints_2/`):
  - Mỗi ảnh trong 43,800 ảnh Test chỉ đọc đĩa và làm mờ `ImageFilter.GaussianBlur(radius=σ)` DUY NHẤT 1 lần.
  - Nhánh `CLIP ViT-B/16` (đóng băng chung cho cả Stage A và Stage B+C) chỉ chạy DUY NHẤT 1 lần/ảnh.
  - Chạy song song 2 nhánh `Spatial` (A & B+C) và 2 nhánh `Spectral` (A 1ch & B+C 4ch+Hann) trong cùng batch.
  - Suy luận toàn bộ 14 mô hình của Stage A và 14 mô hình của Stage B+C, xuất JSON chuẩn schema
    tại `code/system/reports/blur_robustness/blur_robustness.json` và tự động gọi
    `generate_chapter4_tables.py` để điền hoàn chỉnh Bảng 1.4b!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = CURRENT_DIR.parent
CODE_DIR = SYSTEM_DIR.parent
ROOT_DIR = CODE_DIR.parent
BRANCH_DIR = SYSTEM_DIR / "branch"
PREP_DATA_DIR = SYSTEM_DIR / "prepare_data"
TRAIN_DIR = SYSTEM_DIR / "train"
PREPROC_DIR = CODE_DIR / "pre_processing" / "pre_processing_all_and_branchs"

for _p in (str(CURRENT_DIR), str(BRANCH_DIR), str(PREP_DATA_DIR), str(TRAIN_DIR), str(PREPROC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from split_dataset import get_split_dataframes
from pre_processing_for_all import CommonProcess
from pre_processing_EfficientNet import EfficientNetPreprocessor
from pre_processing_CLIP import CLIPPreprocessor
from pre_processing_FFT import FFTPreprocessor
from EfficientNet import SpatialBranch
from CLIP import SemanticBranch
from FFT import SpectralBranch
from Fusion_mlp import FusionMLP
from metrics import (
    ALL_AI_GENERATORS,
    KNOWN_GENERATORS,
    REAL_MODEL_NAME,
    UNSEEN_GENERATORS,
    compute_binary_metrics,
    evaluate_by_generator,
)

DEFAULT_DATASET_ROOT = ROOT_DIR / "dataset" / "Defactify_dataset"
DEFAULT_METADATA_PATH = DEFAULT_DATASET_ROOT / "metadata.csv"
DEFAULT_STAGE_A_DIR = SYSTEM_DIR / "checkpoints"
DEFAULT_STAGE_BC_DIR = SYSTEM_DIR / "checkpoints_2"
DEFAULT_OUT_DIR = CURRENT_DIR / "blur_robustness"


def save_json_atomic(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    return path


# ==============================================================================
# DATASET ĐỌC 1 LẦN -> BLUR σ -> SINH VIEW CHO CẢ STAGE A (1ch FFT) & STAGE B+C (4ch FFT)
# ==============================================================================
class DualProfileBlurTestDataset(Dataset):
    """
    Đọc 1 ảnh gốc Defactify -> Chuẩn hóa EXIF/RGB -> GaussianBlur(radius=sigma) (nếu sigma > 0)
    -> Tạo cặp `view_native` (224x224, reflect pad nếu cần) và `view_global`
    -> Xuất đồng thời:
        - `spatial`    : (3, 224, 224) dùng chung cho Spatial A và Spatial B+C
        - `semantic`   : (3, 224, 224) dùng chung cho CLIP A và CLIP B+C
        - `spectral_a` : (1, 224, 224) cho Spectral Stage A (raw, no Hann)
        - `spectral_bc`: (4, 224, 224) cho Spectral Stage B+C (ycbcr_residual, Hann)
    """

    def __init__(
        self,
        filepaths: Sequence[str],
        dataset_root: Path,
        sigma: float,
        fft_a_cfg: Mapping[str, Any],
        fft_bc_cfg: Mapping[str, Any],
    ) -> None:
        self.filepaths = [str(p) for p in filepaths]
        self.dataset_root = Path(dataset_root)
        self.sigma = float(sigma)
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
        rel_fp = self.filepaths[idx]
        full_p = Path(rel_fp)
        if not full_p.is_absolute():
            full_p = self.dataset_root / rel_fp

        with Image.open(full_p) as raw_im:
            raw_im.load()
            img = self.common._normalize_pil_image(raw_im)
        if self.sigma > 0.0:
            img = img.filter(ImageFilter.GaussianBlur(radius=self.sigma))

        # Gọi CommonProcess trên ảnh PIL đã làm mờ để khớp 100% trình tự Blur -> CenterCrop
        common_out = self.common(img)
        t_spa = self.prep_spatial(common_out)
        t_sem = self.prep_semantic(common_out)
        t_fft_a = self.prep_fft_a(common_out)
        t_fft_bc = self.prep_fft_bc(common_out)
        return idx, t_spa, t_sem, t_fft_a, t_fft_bc


# ==============================================================================
# NẠP ĐẦY ĐỦ 14 MÔ HÌNH CHO MỖI HỒ SƠ (STAGE A & STAGE B+C)
# ==============================================================================
def _load_fusion_mlp(ckpt_path: Path, default_branches: Tuple[str, ...], device: torch.device) -> FusionMLP:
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
    """Nạp Spatial, Spectral và toàn bộ các mô hình Stage 2 (14 cấu hình) của 1 hồ sơ."""
    # Stage 1 Spatial
    spatial = SpatialBranch(pretrained=False, dropout=0.2)
    s_ckpt = torch.load(ckpt_dir / "spatial_baseline" / "best_spatial.pth", map_location="cpu", weights_only=False)
    spatial.load_state_dict(s_ckpt["model_state_dict"], strict=True)
    spatial.to(device).eval()
    for p in spatial.parameters():
        p.requires_grad_(False)

    # Stage 1 Spectral (tự nhận diện 1ch Stage A hay 4ch+Radial Stage B+C)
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

    # Stage 2 Models
    s2 = ckpt_dir / "stage2"
    stage2_models: Dict[str, Tuple[Tuple[str, ...], FusionMLP]] = {
        "fusion_baseline": (("spatial", "semantic", "spectral"), _load_fusion_mlp(s2 / "fusion_baseline" / "best_fusion.pth", ("spatial", "semantic", "spectral"), device)),
        "fusion_branch_dropout": (("spatial", "semantic", "spectral"), _load_fusion_mlp(s2 / "branch_dropout" / "best_fusion_dropout.pth", ("spatial", "semantic", "spectral"), device)),
        "fusion_gated": (("spatial", "semantic", "spectral"), _load_fusion_mlp(s2 / "gated_fusion" / "best_fusion_gated.pth", ("spatial", "semantic", "spectral"), device)),
        "ablation_spatial": (("spatial",), _load_fusion_mlp(s2 / "ablation" / "spatial" / "best_spatial.pth", ("spatial",), device)),
        "ablation_semantic": (("semantic",), _load_fusion_mlp(s2 / "ablation" / "semantic" / "best_semantic.pth", ("semantic",), device)),
        "ablation_spectral": (("spectral",), _load_fusion_mlp(s2 / "ablation" / "spectral" / "best_spectral.pth", ("spectral",), device)),
        "ablation_spatial_semantic": (("spatial", "semantic"), _load_fusion_mlp(s2 / "ablation" / "spatial_semantic" / "best_spatial_semantic.pth", ("spatial", "semantic"), device)),
        "ablation_spatial_spectral": (("spatial", "spectral"), _load_fusion_mlp(s2 / "ablation" / "spatial_spectral" / "best_spatial_spectral.pth", ("spatial", "spectral"), device)),
        "ablation_semantic_spectral": (("semantic", "spectral"), _load_fusion_mlp(s2 / "ablation" / "semantic_spectral" / "best_semantic_spectral.pth", ("semantic", "spectral"), device)),
    }

    return {
        "ckpt_dir": str(ckpt_dir),
        "spatial": spatial,
        "semantic": shared_semantic,
        "spectral": spectral,
        "spectral_arch": spec_arch,
        "stage2": stage2_models,
    }


def compute_metrics_entry(
    df: pd.DataFrame,
    logits: np.ndarray,
    sigma: float,
) -> Dict[str, Any]:
    targets = df["label_a"].to_numpy(dtype=np.float64)
    model_names = df["model_name"].astype(str).tolist()
    models_arr = np.asarray(model_names, dtype=object)

    real_mask = models_arr == REAL_MODEL_NAME
    n_real = int(real_mask.sum())
    gen_counts = {
        g: int((models_arr == g).sum())
        for g in ALL_AI_GENERATORS
        if int((models_arr == g).sum()) > 0
    }
    is_balanced_1to1 = bool(
        n_real > 0 and len(gen_counts) > 0 and all(cnt == n_real for cnt in gen_counts.values())
    )

    gen_report = evaluate_by_generator(
        y_true=targets,
        y_pred=logits,
        model_names=model_names,
        from_logits=True,
        require_balanced_pairs=is_balanced_1to1,
        strict_known_generators=True,
    )
    known_mask = real_mask | np.isin(models_arr, KNOWN_GENERATORS)
    unseen_mask = real_mask | np.isin(models_arr, UNSEEN_GENERATORS)
    pooled_known = compute_binary_metrics(targets[known_mask], logits[known_mask], from_logits=True)
    pooled_unseen = compute_binary_metrics(targets[unseen_mask], logits[unseen_mask], from_logits=True)

    return {
        "blur_sigma": float(sigma),
        "num_samples": int(len(df)),
        "num_real": n_real,
        "generator_sample_counts": gen_counts,
        "is_balanced_1to1_per_generator": is_balanced_1to1,
        "overall": gen_report["overall"],
        "macro_avg_known": gen_report["macro_avg_known"],
        "macro_avg_unseen": gen_report["macro_avg_unseen"],
        "macro_avg_all": gen_report["macro_avg_all"],
        "pooled_known": pooled_known,
        "pooled_unseen": pooled_unseen,
        "per_generator": gen_report["per_generator"],
    }


def evaluate_dual_profiles_at_sigma(
    df: pd.DataFrame,
    dataset_root: Path,
    sigma: float,
    bundle_a: Mapping[str, Any],
    bundle_bc: Mapping[str, Any],
    device: torch.device,
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    log_every_batches: int = 40,
    live_log_path: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], float]:
    """
    Single-pass dual-profile inference trên toàn bộ `df` tại mức làm mờ `sigma`.
    """
    n_total = len(df)
    ds = DualProfileBlurTestDataset(
        filepaths=df["filepath"].astype(str).tolist(),
        dataset_root=dataset_root,
        sigma=sigma,
        fft_a_cfg=bundle_a["spectral_arch"],
        fft_bc_cfg=bundle_bc["spectral_arch"],
    )
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(int(num_workers) > 0),
    )

    all_model_keys = [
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
    logits_a = {k: np.empty(n_total, dtype=np.float64) for k in all_model_keys}
    logits_bc = {k: np.empty(n_total, dtype=np.float64) for k in all_model_keys}

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def _log(msg: str) -> None:
        print(msg, flush=True)
        if live_log_path is not None:
            live_log_path.parent.mkdir(parents=True, exist_ok=True)
            with live_log_path.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")

    def _run_stage2_into(
        bundle: Mapping[str, Any],
        feat_sp: torch.Tensor,
        feat_sem: torch.Tensor,
        feat_spe: torch.Tensor,
        logit_sp: torch.Tensor,
        logit_sem: torch.Tensor,
        logit_spe: torch.Tensor,
        store: Dict[str, np.ndarray],
        idx_np: np.ndarray,
    ) -> None:
        store["spatial_branch_head"][idx_np] = logit_sp.float().cpu().numpy()
        store["semantic_probe"][idx_np] = logit_sem.float().cpu().numpy()
        store["spectral_branch_head"][idx_np] = logit_spe.float().cpu().numpy()

        feats = {"spatial": feat_sp.float(), "semantic": feat_sem.float(), "spectral": feat_spe.float()}
        for m_name, (brs, mdl) in bundle["stage2"].items():
            sub_inp = {b: feats[b] for b in brs}
            if m_name == "fusion_gated":
                # Dùng chính xác cơ chế Dual-Mode Post-hoc Calibration của FusionMLP
                fg = mdl.forward_with_gate_weights(sub_inp)
                raw_z = fg["raw_logit"].float().view(-1)
                t_val = float(fg.get("temperature", 1.0))
                bench_tau = float(fg.get("benchmark_logit_shift", 0.0))
                if abs(bench_tau) < 1e-12 and abs(float(fg.get("logit_shift", 0.0))) > 1e-12:
                    bench_tau = float(fg["logit_shift"])
                safe_z = fg["t_scaled_logit"].float().view(-1)
                bench_z = (raw_z - bench_tau) / t_val
                store["fusion_gated_safe"][idx_np] = safe_z.cpu().numpy()
                store["fusion_gated_calibrated"][idx_np] = bench_z.cpu().numpy()
            else:
                z = mdl(sub_inp).float().view(-1)
                store[m_name][idx_np] = z.cpu().numpy()

    _log(
        f"\n====================================================================================\n"
        f"[START] ĐÁNH GIÁ GAUSSIAN BLUR σ = {sigma:.1f} | Tổng ảnh: {n_total:,} | "
        f"Batch={batch_size} | Workers={num_workers} | Dual-Profile (Stage A + Stage B+C)\n"
        f"===================================================================================="
    )
    t0 = time.perf_counter()
    done = 0

    with torch.inference_mode():
        for step, (idxs, t_spa, t_sem, t_fft_a, t_fft_bc) in enumerate(loader, start=1):
            idx_np = idxs.numpy()
            t_spa = t_spa.to(device, non_blocking=True)
            t_sem = t_sem.to(device, non_blocking=True)
            t_fft_a = t_fft_a.to(device, non_blocking=True)
            t_fft_bc = t_fft_bc.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    # CLIP chạy DUY NHẤT 1 lần dùng chung cho cả Stage A và Stage B+C
                    f_sem = bundle_bc["semantic"].forward_features(t_sem)
                    z_sem = bundle_bc["semantic"].forward_head(f_sem).view(-1)

                    f_spa_a = bundle_a["spatial"].forward_features(t_spa)
                    z_spa_a = bundle_a["spatial"].classifier(f_spa_a).view(-1)

                    f_spa_bc = bundle_bc["spatial"].forward_features(t_spa)
                    z_spa_bc = bundle_bc["spatial"].classifier(f_spa_bc).view(-1)

                    f_spe_a = bundle_a["spectral"].forward_features(t_fft_a)
                    z_spe_a = bundle_a["spectral"].classifier(f_spe_a).view(-1)

                    f_spe_bc = bundle_bc["spectral"].forward_features(t_fft_bc)
                    z_spe_bc = bundle_bc["spectral"].classifier(f_spe_bc).view(-1)
            else:
                f_sem = bundle_bc["semantic"].forward_features(t_sem)
                z_sem = bundle_bc["semantic"].forward_head(f_sem).view(-1)
                f_spa_a = bundle_a["spatial"].forward_features(t_spa)
                z_spa_a = bundle_a["spatial"].classifier(f_spa_a).view(-1)
                f_spa_bc = bundle_bc["spatial"].forward_features(t_spa)
                z_spa_bc = bundle_bc["spatial"].classifier(f_spa_bc).view(-1)
                f_spe_a = bundle_a["spectral"].forward_features(t_fft_a)
                z_spe_a = bundle_a["spectral"].classifier(f_spe_a).view(-1)
                f_spe_bc = bundle_bc["spectral"].forward_features(t_fft_bc)
                z_spe_bc = bundle_bc["spectral"].classifier(f_spe_bc).view(-1)

            # Stage 2 chạy FP32 tuyệt đối chính xác
            _run_stage2_into(bundle_a, f_spa_a, f_sem, f_spe_a, z_spa_a, z_sem, z_spe_a, logits_a, idx_np)
            _run_stage2_into(bundle_bc, f_spa_bc, f_sem, f_spe_bc, z_spa_bc, z_sem, z_spe_bc, logits_bc, idx_np)

            done += len(idx_np)
            if step % int(log_every_batches) == 0 or step == len(loader):
                dt = time.perf_counter() - t0
                spd = done / max(dt, 1e-6)
                eta = (n_total - done) / max(spd, 1e-6) / 60.0
                vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if use_amp else 0.0
                _log(
                    f"[{time.strftime('%H:%M:%S')}][BLUR σ={sigma:.1f}] "
                    f"{done:>6,}/{n_total:,} ({100.0*done/n_total:5.1f}%) | "
                    f"Spd={spd:5.1f} img/s | Elapsed={dt/60.0:4.1f}m | ETA={eta:4.1f}m | VRAM={vram:.0f}MB"
                )

    elapsed = time.perf_counter() - t0
    rep_a = {k: compute_metrics_entry(df, logits_a[k], sigma) for k in all_model_keys}
    rep_bc = {k: compute_metrics_entry(df, logits_bc[k], sigma) for k in all_model_keys}

    fg_a = rep_a["fusion_gated_calibrated"]
    fg_bc = rep_bc["fusion_gated_calibrated"]
    _log(
        f"  >>> [XONG BLUR σ={sigma:.1f} trong {elapsed/60.0:.2f} phút]\n"
        f"      Stage A   ★FusionCal: All-5 AUC={fg_a['macro_avg_all']['auc']:.4f} | "
        f"Unseen AUC={fg_a['macro_avg_unseen']['auc']:.4f} | Unseen Bal={fg_a['macro_avg_unseen']['balanced_acc']*100:.2f}% | "
        f"Real FPR={fg_a['overall']['fpr']*100:.2f}%\n"
        f"      Stage B+C ★FusionCal: All-5 AUC={fg_bc['macro_avg_all']['auc']:.4f} | "
        f"Unseen AUC={fg_bc['macro_avg_unseen']['auc']:.4f} | Unseen Bal={fg_bc['macro_avg_unseen']['balanced_acc']*100:.2f}% | "
        f"Real FPR={fg_bc['overall']['fpr']*100:.2f}%"
    )
    return rep_a, rep_bc, elapsed


def main() -> None:
    p = argparse.ArgumentParser(
        description="Đánh giá độ bền Gaussian Blur (σ = 1, 2) trên 43,800 ảnh Test cho Stage A vs Stage B+C."
    )
    p.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--sanity-only", action="store_true", help="Chạy kiểm thử 120 ảnh phân tầng (σ=0, 1, 2) và đối chiếu.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_df = get_split_dataframes(metadata_path=str(DEFAULT_METADATA_PATH))
    test_df = test_df.reset_index(drop=True)
    assert len(test_df) == 43800, f"Kỳ vọng 43,800 ảnh Test, nhận {len(test_df)}"

    # Nạp CLIP dùng chung 1 lần cho cả Stage A và Stage B+C
    shared_semantic = SemanticBranch(model_name="ViT-B-16", pretrained="openai", dropout=0.0, l2_normalize=True)
    sem_ckpt = torch.load(
        DEFAULT_STAGE_BC_DIR / "semantic_baseline" / "best_semantic.pth",
        map_location="cpu",
        weights_only=False,
    )
    missing, unexpected = shared_semantic.load_state_dict(sem_ckpt["model_state_dict"], strict=False)
    assert len(unexpected) == 0 and all(k.startswith("visual.") for k in missing)
    shared_semantic.to(device).eval()
    for prm in shared_semantic.parameters():
        prm.requires_grad_(False)

    bundle_a = load_profile_bundle(DEFAULT_STAGE_A_DIR, device, shared_semantic)
    bundle_bc = load_profile_bundle(DEFAULT_STAGE_BC_DIR, device, shared_semantic)

    if args.sanity_only:
        sub_df = pd.concat(
            [test_df[test_df["model_name"] == m].iloc[:20] for m in [REAL_MODEL_NAME] + ALL_AI_GENERATORS],
            ignore_index=True,
        )
        print(f"=== SANITY CHECK BLUR PIPELINE ({len(sub_df)} ảnh phân tầng) ===")
        for s in (0.0, 1.0, 2.0):
            ra, rbc, dt = evaluate_dual_profiles_at_sigma(
                sub_df, DEFAULT_DATASET_ROOT, s, bundle_a, bundle_bc, device,
                batch_size=32, num_workers=2, log_every_batches=2,
            )
            print(
                f"  Sanity σ={s:.1f} OK ({dt:.1f}s) | "
                f"StageA Cal Unseen Bal={ra['fusion_gated_calibrated']['macro_avg_unseen']['balanced_acc']*100:.2f}% | "
                f"StageBC Cal Unseen Bal={rbc['fusion_gated_calibrated']['macro_avg_unseen']['balanced_acc']*100:.2f}%"
            )
        print("=== SANITY CHECK 100% PASS ===")
        return

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DEFAULT_OUT_DIR / "blur_robustness.json"
    live_log = DEFAULT_OUT_DIR / "blur_eval.log"

    if out_json.is_file():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        payload = {
            "num_samples": len(test_df),
            "sigmas_requested": [float(s) for s in args.sigmas],
            "sigmas_evaluated": [],
            "by_sigma": {},
        }

    for sigma in args.sigmas:
        s_key = f"sigma_{float(sigma):.1f}"
        rep_a, rep_bc, elapsed = evaluate_dual_profiles_at_sigma(
            test_df,
            DEFAULT_DATASET_ROOT,
            float(sigma),
            bundle_a,
            bundle_bc,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            log_every_batches=40,
            live_log_path=live_log,
        )
        payload["by_sigma"][s_key] = {
            "sigma": float(sigma),
            "elapsed_sec": float(elapsed),
            "stage_a": rep_a,
            "stage_bc": rep_bc,
        }
        if float(sigma) not in payload["sigmas_evaluated"]:
            payload["sigmas_evaluated"].append(float(sigma))
        save_json_atomic(payload, out_json)

    # Tự động cập nhật lại bộ Bảng Chương 4 (điền hoàn chỉnh Bảng 1.4b)
    import generate_chapter4_tables

    generate_chapter4_tables.main()
    print(f"\n=== HOÀN TẤT BƯỚC 2 (GAUSSIAN BLUR σ={args.sigmas}) -> {out_json} ===")


if __name__ == "__main__":
    main()
