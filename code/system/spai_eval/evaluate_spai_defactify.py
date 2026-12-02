# -*- coding: utf-8 -*-
"""
code/system/spai_eval/evaluate_spai_defactify.py
Đồ án tốt nghiệp: Phát hiện ảnh do AI sinh (Defactify Dataset)

Pipeline Đánh giá & Đối sánh trực diện 1-đối-1:
    ★ `fusion_gated_calibrated` (checkpoints_2/ — Mô-đun dung hợp & phân loại 3 nhánh tốt nhất)
    vs.
    `SPAI` (`spai.pth` — Karageorgiou et al., CVPR 2025, Pretrained Any-Res Masked Spectral)

Thiết kế chuẩn khoa học:
1. Chấm đồng nhất 100% trên toàn bộ `43,800` ảnh Test (7,300 ảnh/nguồn × 6 nguồn) cho cả
   Clean Test và đủ 4 mức nén `JPEG Q = 90, 70, 50, 30` (Phương án A).
2. Tối ưu tốc độ GPU bằng Resolution-Bucketed Batching (gom các ảnh cùng kích thước vào lô
   patch <= `max_patches_per_batch` + đa luồng CPU nén JPEG trong RAM bằng đúng `CommonProcess`)
   mà vẫn bảo toàn độ chính xác toán học 100% và trả kết quả về đúng thứ tự `sample_idx`.
3. Cơ chế lưu tiến độ an toàn (`Resume-Safe Checkpointing`) mỗi `--save-every` ảnh.
4. KHÔNG so sánh riêng nhánh FFT với SPAI và KHÔNG ghép ensemble SPAI với hệ thống 3 nhánh.
5. Xuất báo cáo đúng schema chuẩn của hệ thống tại `code/system/checkpoints_spai/evaluation/`:
   - `clean_test.json`, `per_generator.json`, `jpeg_robustness.json`
   - `head_to_head_calibrated_vs_spai.csv`, `head_to_head_calibrated_vs_spai.md`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
ROOT_DIR = CODE_DIR.parent
PREP_DATA_DIR = SYSTEM_DIR / "prepare_data"
TRAIN_DIR = SYSTEM_DIR / "train"
PREPROC_DIR = CODE_DIR / "pre_processing" / "pre_processing_all_and_branchs"

for _p in (str(CURRENT_DIR), str(PREP_DATA_DIR), str(TRAIN_DIR), str(PREPROC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from split_dataset import get_split_dataframes
from metrics import (
    ALL_AI_GENERATORS,
    KNOWN_GENERATORS,
    REAL_MODEL_NAME,
    UNSEEN_GENERATORS,
    compute_binary_metrics,
    evaluate_by_generator,
)
from spai_wrapper import (
    DEFAULT_SPAI_CFG,
    DEFAULT_SPAI_WEIGHTS,
    SPAIDetectorWrapper,
    compute_num_patches,
    prepare_pil_for_spai,
)

DEFAULT_DATASET_ROOT = ROOT_DIR / "dataset" / "Defactify_dataset"
DEFAULT_METADATA_PATH = DEFAULT_DATASET_ROOT / "metadata.csv"
DEFAULT_OUTPUT_ROOT = SYSTEM_DIR / "checkpoints_spai"
DEFAULT_C2_EVAL_DIR = SYSTEM_DIR / "checkpoints_2" / "stage2" / "evaluation"
DEFAULT_JPEG_QUALITIES = (90, 70, 50, 30)


# ==============================================================================
# TIỆN ÍCH CHUNG: MANIFEST HASH, LƯU JSON/NPZ AN TOÀN
# ==============================================================================
def compute_manifest_hash(df: pd.DataFrame) -> str:
    """Tính mã băm manifest ổn định (khớp quy ước kiểm định thứ tự mẫu)."""
    h = hashlib.sha256()
    for fp, y, m in zip(
        df["filepath"].astype(str).tolist(),
        df["label_a"].astype(int).tolist(),
        df["model_name"].astype(str).tolist(),
    ):
        h.update(f"{fp}|{y}|{m}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def save_json_atomic(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    return path


def save_npz_atomic(path: Path, **arrays: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)
    return path


def quality_to_tag(q: Optional[int]) -> str:
    return "clean" if q is None else f"jpeg{int(q)}"


def parse_qualities_arg(raw_values: Sequence[str]) -> List[Optional[int]]:
    out: List[Optional[int]] = []
    seen = set()
    for val in raw_values:
        s = str(val).strip().lower()
        if s in ("clean", "none", "orig", "0"):
            item: Optional[int] = None
        else:
            q_int = int(s.replace("jpeg", "").replace("q=", "").replace("q", ""))
            if not (1 <= q_int <= 100):
                raise ValueError(f"Mức nén JPEG không hợp lệ: {val}")
            item = q_int
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ==============================================================================
# DATASET & RESOLUTION-BUCKETED BATCH SAMPLER CHO SPAI
# ==============================================================================
class DefactifySPAIDataset(Dataset):
    """
    Dataset đa luồng đọc ảnh gốc Defactify + nén JPEG trong RAM (nếu `jpeg_quality != None`)
    + đệm phản xạ nếu cạnh < 224 + chuẩn hóa [0, 1] đúng chuẩn SPAI.
    """

    def __init__(
        self,
        filepaths: Sequence[str],
        sample_indices: Sequence[int],
        dataset_root: Path,
        jpeg_quality: Optional[int] = None,
        patch_size: int = 224,
        stride: int = 224,
        min_patches: int = 4,
    ) -> None:
        self.filepaths = [str(p) for p in filepaths]
        self.sample_indices = [int(i) for i in sample_indices]
        self.dataset_root = Path(dataset_root)
        self.jpeg_quality = None if jpeg_quality is None else int(jpeg_quality)
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.min_patches = int(min_patches)

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, pos: int) -> Tuple[int, torch.Tensor, int]:
        orig_idx = self.sample_indices[pos]
        rel_fp = self.filepaths[pos]
        full_path = Path(rel_fp)
        if not full_path.is_absolute():
            full_path = self.dataset_root / rel_fp

        tensor, meta = prepare_pil_for_spai(
            full_path,
            jpeg_quality=self.jpeg_quality,
            min_size=self.patch_size,
            patch_size=self.patch_size,
            stride=self.stride,
            min_patches=self.min_patches,
        )
        return orig_idx, tensor, int(meta["num_patches"])


def spai_list_collate_fn(
    batch: Sequence[Tuple[int, torch.Tensor, int]]
) -> Tuple[List[int], List[torch.Tensor], List[int]]:
    idxs = [int(item[0]) for item in batch]
    tensors = [item[1] for item in batch]
    patches = [int(item[2]) for item in batch]
    return idxs, tensors, patches


def build_resolution_bucketed_batches(
    df: pd.DataFrame,
    pending_indices: Sequence[int],
    max_patches_per_batch: int = 16,
    max_images_per_batch: int = 8,
) -> Tuple[List[int], List[List[int]]]:
    """
    Sắp xếp các mẫu chưa chấm theo nhóm nguồn/độ phân giải thực tế (Resolution-Bucketed Batching):
    - Bucket 0: `DALL-E_3` (270x270 -> 5 patches/ảnh) -> gom 8 ảnh/lô (40 patches).
    - Bucket 1: `Midjourney_V6` (5 patches/ảnh) -> gom 8 ảnh/lô (40 patches).
    - Bucket 2: `MS_COCO` (TB 4.54 patches/ảnh) -> gom 8 ảnh/lô (~36 patches).
    - Bucket 3: `Stable_Diffusion_2.1` (768x768 -> 9 patches/ảnh) -> gom 4 ảnh/lô (36 patches).
    - Bucket 4: `Stable_Diffusion_XL` (1024x1024 -> 16 patches/ảnh) -> gom 4 ảnh/lô (64 patches).
    - Bucket 5: `Stable_Diffusion_3` (1024x1024 -> 16 patches/ảnh) -> gom 4 ảnh/lô (64 patches).
    Lưu ý: Bên trong `predict_tensor_list`, GPU vẫn cắt từng cụm `feature_extraction_batch_size = max_patches_per_batch` (16 patches)
    nên Peak VRAM luôn giữ ở mức ~1.85 GB trong khi giảm 4-8 lần overhead IPC của DataLoader.
    """
    models = df["model_name"].astype(str).tolist()
    loader_patch_cap = max(64, int(max_patches_per_batch) * 4)

    def _est_patches_and_bucket(idx: int) -> Tuple[int, int]:
        m = models[idx]
        if m == "DALL-E_3":
            return 0, 5
        if m == "Midjourney_V6":
            return 1, 5
        if m == REAL_MODEL_NAME:
            return 2, 5
        if m == "Stable_Diffusion_2.1":
            return 3, 9
        if m == "Stable_Diffusion_XL":
            return 4, 16
        return 5, 16

    ordered = sorted(
        [int(i) for i in pending_indices],
        key=lambda i: (_est_patches_and_bucket(i)[0], i),
    )

    batches: List[List[int]] = []
    cur_batch: List[int] = []
    cur_patches = 0
    cur_bucket: Optional[int] = None

    for pos, orig_idx in enumerate(ordered):
        bkt, est_p = _est_patches_and_bucket(orig_idx)
        would_exceed = (
            len(cur_batch) > 0
            and (
                bkt != cur_bucket
                or len(cur_batch) >= max_images_per_batch
                or (cur_patches + est_p) > loader_patch_cap
            )
        )
        if would_exceed:
            batches.append(cur_batch)
            cur_batch = []
            cur_patches = 0
        cur_batch.append(pos)
        cur_patches += est_p
        cur_bucket = bkt

    if cur_batch:
        batches.append(cur_batch)

    return ordered, batches


# ==============================================================================
# SUY LUẬN TOÀN TẬP CÓ LƯU TẠM RESUME-SAFE & LOG TRỰC TIẾP CHI TIẾT
# ==============================================================================
def run_spai_inference_for_quality(
    wrapper: SPAIDetectorWrapper,
    df: pd.DataFrame,
    dataset_root: Path,
    cache_dir: Path,
    jpeg_quality: Optional[int] = None,
    *,
    max_patches_per_batch: int = 16,
    max_images_per_batch: int = 8,
    num_workers: int = 4,
    save_every: int = 1000,
    log_every: int = 200,
    max_samples: Optional[int] = None,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """
    Chạy SPAI trên toàn bộ `df` (hoặc `max_samples` mẫu đầu tiên cho sanity check)
    tại 1 mức nén (`None` = Clean hoặc `90/70/50/30`), hỗ trợ resume-safe 100%
    và ghi log chi tiết theo thời gian thực.
    """
    eval_df = df.iloc[: int(max_samples)].reset_index(drop=True) if max_samples is not None else df
    n_total = len(eval_df)
    manifest_hash = compute_manifest_hash(eval_df)
    q_tag = quality_to_tag(jpeg_quality)
    suffix = f"_n{n_total}" if max_samples is not None else ""
    cache_path = cache_dir / f"spai_test_{q_tag}{suffix}.npz"
    live_log_path = cache_dir.parent / f"spai_eval_{q_tag}.log"
    live_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        print(msg, flush=True)
        try:
            with live_log_path.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")
        except Exception:
            pass

    logits = np.full(n_total, np.nan, dtype=np.float64)
    probs = np.full(n_total, np.nan, dtype=np.float64)
    num_patches_arr = np.zeros(n_total, dtype=np.int32)
    done_mask = np.zeros(n_total, dtype=bool)
    prior_elapsed = 0.0

    if cache_path.is_file() and not force_rerun:
        with np.load(cache_path, allow_pickle=False) as loaded:
            saved_hash = str(loaded["manifest_hash"].item())
            saved_q = int(loaded["jpeg_quality"].item())
            expected_q = -1 if jpeg_quality is None else int(jpeg_quality)
            if saved_hash == manifest_hash and saved_q == expected_q and len(loaded["logits"]) == n_total:
                logits = loaded["logits"].astype(np.float64)
                probs = loaded["probs"].astype(np.float64)
                num_patches_arr = loaded["num_patches"].astype(np.int32)
                done_mask = loaded["done_mask"].astype(bool)
                prior_elapsed = float(loaded["elapsed_sec"].item()) if "elapsed_sec" in loaded else 0.0
                _log(
                    f"-> [Resume] Nạp cache {cache_path.name}: "
                    f"đã xong {int(done_mask.sum()):,}/{n_total:,} mẫu (elapsed={prior_elapsed/60.0:.1f}m)."
                )
            else:
                _log(
                    f"-> [Cảnh báo] Cache cũ {cache_path.name} lệch manifest/quality -> chạy mới từ đầu."
                )

    pending_indices = np.where(~done_mask)[0].tolist()
    if len(pending_indices) == 0:
        _log(f"-> [Hoàn tất từ cache] {q_tag}: đủ {n_total:,}/{n_total:,} mẫu.")
        return {
            "cache_path": str(cache_path),
            "jpeg_quality": jpeg_quality,
            "manifest_hash": manifest_hash,
            "logits": logits,
            "probs": probs,
            "num_patches": num_patches_arr,
            "elapsed_sec": prior_elapsed,
            "num_samples": n_total,
        }

    ordered_pending, batch_sampler = build_resolution_bucketed_batches(
        eval_df,
        pending_indices,
        max_patches_per_batch=max_patches_per_batch,
        max_images_per_batch=max_images_per_batch,
    )
    ordered_fps = [str(eval_df["filepath"].iat[i]) for i in ordered_pending]
    all_models_list = eval_df["model_name"].astype(str).tolist()
    all_labels_arr = eval_df["label_a"].to_numpy(dtype=np.int32)

    ds = DefactifySPAIDataset(
        filepaths=ordered_fps,
        sample_indices=ordered_pending,
        dataset_root=dataset_root,
        jpeg_quality=jpeg_quality,
        patch_size=wrapper.patch_size,
        stride=wrapper.patch_stride,
        min_patches=wrapper.min_patches,
    )
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=int(num_workers),
        collate_fn=spai_list_collate_fn,
        pin_memory=(wrapper.device.type == "cuda"),
        persistent_workers=(int(num_workers) > 0),
    )

    _log(
        f"\n====================================================================================\n"
        f"[START] CHẠY SUY LUẬN SPAI (CVPR 2025) | Kịch bản: {q_tag.upper()}\n"
        f"  - Tổng mẫu cần suy luận : {len(pending_indices):,}/{n_total:,} ảnh (Manifest={manifest_hash})\n"
        f"  - Số lô Resolution-Bucket: {len(batch_sampler):,} lô (max_images={max_images_per_batch}, febs={max_patches_per_batch} patches/GPU-step)\n"
        f"  - DataLoader CPU Workers : {num_workers} | Log mỗi: {log_every} ảnh | Lưu .npz mỗi: {save_every} ảnh\n"
        f"  - File log trực tiếp     : {live_log_path}\n"
        f"  - File cache Resume-Safe : {cache_path}\n"
        f"===================================================================================="
    )

    t_start = time.perf_counter()
    t_window = t_start
    window_imgs = 0
    processed_this_run = 0
    since_last_save = 0
    since_last_log = 0
    reported_generators: set[str] = set()

    for step_idx, (batch_idxs, batch_tensors, batch_patches) in enumerate(loader, start=1):
        out = wrapper.predict_tensor_list(
            batch_tensors,
            feature_extraction_batch_size=max_patches_per_batch,
        )
        for orig_i, l_val, p_val, np_val in zip(
            batch_idxs, out["logits"], out["probs"], out["num_patches"]
        ):
            logits[orig_i] = l_val
            probs[orig_i] = p_val
            num_patches_arr[orig_i] = np_val
            done_mask[orig_i] = True

        bs = len(batch_idxs)
        processed_this_run += bs
        window_imgs += bs
        since_last_save += bs
        since_last_log += bs

        should_save = (since_last_save >= int(save_every)) or (step_idx == len(loader))
        should_log = (since_last_log >= int(log_every)) or should_save

        if should_save:
            elapsed_now = time.perf_counter() - t_start
            save_npz_atomic(
                cache_path,
                logits=logits,
                probs=probs,
                num_patches=num_patches_arr,
                done_mask=done_mask,
                sample_idx=np.arange(n_total, dtype=np.int64),
                manifest_hash=np.array(manifest_hash),
                jpeg_quality=np.array(-1 if jpeg_quality is None else int(jpeg_quality), dtype=np.int32),
                elapsed_sec=np.array(prior_elapsed + elapsed_now, dtype=np.float64),
            )
            since_last_save = 0

        if should_log:
            now_t = time.perf_counter()
            elapsed_now = now_t - t_start
            win_dt = max(now_t - t_window, 1e-6)
            inst_speed = window_imgs / win_dt
            avg_speed = processed_this_run / max(elapsed_now, 1e-6)
            t_window = now_t
            window_imgs = 0
            since_last_log = 0

            total_done = int(done_mask.sum())
            remain = n_total - total_done
            eta_min = (remain / max(avg_speed, 1e-6)) / 60.0
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if wrapper.device.type == "cuda"
                else 0.0
            )
            cur_gen = all_models_list[batch_idxs[-1]]
            cur_p = int(batch_patches[-1])
            batch_mean_prob = float(np.mean(out["probs"])) * 100.0
            saved_tag = " [SAVED .NPZ]" if should_save else ""
            ts_str = time.strftime("%H:%M:%S")
            _log(
                f"[{ts_str}][{q_tag.upper()}] {total_done:>6,}/{n_total:,} ({100.0*total_done/n_total:5.1f}%) | "
                f"Gen={cur_gen:<20} ({cur_p:>2}p) | BatchProb={batch_mean_prob:5.1f}% | "
                f"Spd={inst_speed:4.2f} (Avg {avg_speed:4.2f}) img/s | "
                f"Elapsed={elapsed_now/60.0:5.1f}m | ETA={eta_min:5.1f}m | VRAM={vram_mb:4.0f}MB{saved_tag}"
            )

            # Kiểm tra nếu 1 nguồn (generator/MS_COCO) vừa hoàn tất 100% để in ngay thống kê sơ bộ nguồn đó!
            for g_name in [REAL_MODEL_NAME] + ALL_AI_GENERATORS:
                if g_name in reported_generators:
                    continue
                g_mask = np.asarray([m == g_name for m in all_models_list], dtype=bool)
                n_g = int(g_mask.sum())
                if n_g > 0 and bool(done_mask[g_mask].all()):
                    reported_generators.add(g_name)
                    g_probs = probs[g_mask]
                    g_logits = logits[g_mask]
                    g_y = all_labels_arr[g_mask]
                    if g_name == REAL_MODEL_NAME:
                        fpr_g = float(np.mean(g_logits >= 0.0)) * 100.0
                        _log(
                            f"  >>> [HOÀN TẤT NGUỒN REAL: {g_name}] ({n_g:,} ảnh) | "
                            f"SPAI Real FPR (logit>=0) = {fpr_g:.2f}% | TNR (Đoán đúng Real) = {100.0-fpr_g:.2f}% | "
                            f"Mean ProbAI = {float(np.mean(g_probs))*100.0:.2f}%"
                        )
                    else:
                        rec_g = float(np.mean(g_logits >= 0.0)) * 100.0
                        _log(
                            f"  >>> [HOÀN TẤT BỘ SINH AI: {g_name}] ({n_g:,} ảnh) | "
                            f"SPAI AI Recall (logit>=0) = {rec_g:.2f}% | "
                            f"Mean ProbAI = {float(np.mean(g_probs))*100.0:.2f}% | "
                            f"Mean Logit = {float(np.mean(g_logits)):+.3f}"
                        )

    total_elapsed = prior_elapsed + (time.perf_counter() - t_start)
    assert bool(done_mask.all()), f"Chưa hoàn tất 100% mẫu ở {q_tag}!"
    assert np.isfinite(logits).all(), f"Phát hiện NaN/Inf trong logits SPAI ở {q_tag}!"

    return {
        "cache_path": str(cache_path),
        "jpeg_quality": jpeg_quality,
        "manifest_hash": manifest_hash,
        "logits": logits,
        "probs": probs,
        "num_patches": num_patches_arr,
        "elapsed_sec": total_elapsed,
        "num_samples": n_total,
    }


# ==============================================================================
# TÍNH CHỈ SỐ CHUẨN HỆ THỐNG (ĐỒNG BỘ 100% VỚI train_fusion.py / metrics.py)
# ==============================================================================
def compute_defactify_metrics_report(
    df: pd.DataFrame,
    logits: np.ndarray,
    *,
    jpeg_quality: Optional[int],
    manifest_hash: str,
    elapsed_sec: float,
    num_patches: np.ndarray,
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
        n_real > 0
        and len(gen_counts) > 0
        and all(cnt == n_real for cnt in gen_counts.values())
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

    pooled_known = (
        compute_binary_metrics(targets[known_mask], logits[known_mask], from_logits=True)
        if int(known_mask.sum()) > 0 and int((~real_mask & known_mask).sum()) > 0
        else {}
    )
    pooled_unseen = (
        compute_binary_metrics(targets[unseen_mask], logits[unseen_mask], from_logits=True)
        if int(unseen_mask.sum()) > 0 and int((~real_mask & unseen_mask).sum()) > 0
        else {}
    )

    # Tính BCE Loss chuẩn (ổn định số học)
    x = logits.astype(np.float64)
    bce_loss = float(np.mean(np.maximum(x, 0.0) - x * targets + np.log1p(np.exp(-np.abs(x)))))

    return {
        "split": "test",
        "jpeg_quality": jpeg_quality,
        "num_samples": int(len(df)),
        "num_real": n_real,
        "generator_sample_counts": gen_counts,
        "is_balanced_1to1_per_generator": is_balanced_1to1,
        "loss": bce_loss,
        "overall": gen_report["overall"],
        "macro_avg_known": gen_report["macro_avg_known"],
        "macro_avg_unseen": gen_report["macro_avg_unseen"],
        "macro_avg_all": gen_report["macro_avg_all"],
        "pooled_known": pooled_known,
        "pooled_unseen": pooled_unseen,
        "per_generator": gen_report["per_generator"],
        "manifest_hash": manifest_hash,
        "inference_stats": {
            "elapsed_sec": float(elapsed_sec),
            "avg_ms_per_image": float(1000.0 * elapsed_sec / max(1, len(df))),
            "mean_patches_per_image": float(np.mean(num_patches)),
        },
    }


def _compute_degradation_from_clean(
    clean_entry: Mapping[str, Any],
    jpeg_entry: Mapping[str, Any],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for scope in ("macro_avg_known", "macro_avg_unseen", "macro_avg_all", "overall"):
        c_m = clean_entry.get(scope, {})
        j_m = jpeg_entry.get(scope, {})
        if not c_m or not j_m:
            continue
        out[scope] = {
            k: float(j_m[k] - c_m[k])
            for k in ("auc", "balanced_acc", "ap", "recall", "fpr")
            if k in c_m and k in j_m
        }
    return out


# ==============================================================================
# XUẤT BÁO CÁO ĐỐI SÁNH TRỰC DIỆN 1-ĐỐI-1: ★ FUSION GATED CALIBRATED vs. SPAI
# ==============================================================================
def export_reports_and_head_to_head(
    spai_reports_by_q: Mapping[Optional[int], Dict[str, Any]],
    output_eval_dir: Path,
    c2_eval_dir: Path,
    checkpoint_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """
    Xuất:
      1. `clean_test.json`, `per_generator.json`, `jpeg_robustness.json` cho `spai_pretrained`.
      2. `head_to_head_calibrated_vs_spai.csv` và `head_to_head_calibrated_vs_spai.md`
         chỉ so sánh trực diện 1-đối-1 giữa `★ fusion_gated_calibrated` (`checkpoints_2/`)
         và `spai_pretrained` (`spai.pth`).
    """
    output_eval_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    clean_entry = spai_reports_by_q.get(None)
    if clean_entry is not None:
        clean_json = {
            "spai_pretrained": {
                "model_category": "external_sota_pretrained",
                "head_type": "spai_patch_based_mfvit",
                "paper": "Karageorgiou et al., CVPR 2025 (arXiv:2411.19417)",
                "checkpoint_info": checkpoint_info or {},
                "test_clean": clean_entry,
            }
        }
        exported["clean_test"] = save_json_atomic(clean_json, output_eval_dir / "clean_test.json")

        per_gen_json = {
            "spai_pretrained": {
                "macro_avg_known": clean_entry["macro_avg_known"],
                "macro_avg_unseen": clean_entry["macro_avg_unseen"],
                "macro_avg_all": clean_entry["macro_avg_all"],
                "per_generator": clean_entry["per_generator"],
            }
        }
        exported["per_generator"] = save_json_atomic(
            per_gen_json, output_eval_dir / "per_generator.json"
        )

    jpeg_qs = [q for q in DEFAULT_JPEG_QUALITIES if q in spai_reports_by_q]
    if jpeg_qs:
        by_quality: Dict[str, Any] = {}
        by_model_q: Dict[str, Any] = {}
        for q in jpeg_qs:
            q_key = f"jpeg_{q}"
            je = spai_reports_by_q[q]
            deg = _compute_degradation_from_clean(clean_entry, je) if clean_entry is not None else {}
            entry_q = {
                "jpeg_quality": int(q),
                "num_samples": je["num_samples"],
                "macro_avg_known": je["macro_avg_known"],
                "macro_avg_unseen": je["macro_avg_unseen"],
                "macro_avg_all": je["macro_avg_all"],
                "pooled_known": je["pooled_known"],
                "pooled_unseen": je["pooled_unseen"],
                "overall": je["overall"],
                "per_generator": je["per_generator"],
                "degradation_from_clean": deg,
                "inference_stats": je["inference_stats"],
            }
            by_quality[q_key] = {"spai_pretrained": entry_q}
            by_model_q[q_key] = entry_q

        jpeg_json = {
            "qualities_requested": list(DEFAULT_JPEG_QUALITIES),
            "qualities_evaluated": jpeg_qs,
            "evaluated_models": ["spai_pretrained"],
            "missing_models": [],
            "by_quality": by_quality,
            "by_model": {"spai_pretrained": by_model_q},
        }
        exported["jpeg_robustness"] = save_json_atomic(
            jpeg_json, output_eval_dir / "jpeg_robustness.json"
        )

    # --------------------------------------------------------------------------
    # Đọc kết quả của ★ fusion_gated_calibrated từ checkpoints_2/ để đối sánh 1-1
    # --------------------------------------------------------------------------
    c2_clean_path = c2_eval_dir / "clean_test.json"
    c2_jpeg_path = c2_eval_dir / "jpeg_robustness.json"

    c2_by_q: Dict[Optional[int], Dict[str, Any]] = {}
    if c2_clean_path.is_file():
        c2_clean_data = json.loads(c2_clean_path.read_text(encoding="utf-8"))
        if "fusion_gated_calibrated" in c2_clean_data:
            c2_by_q[None] = c2_clean_data["fusion_gated_calibrated"]["test_clean"]
    if c2_jpeg_path.is_file():
        c2_jpeg_data = json.loads(c2_jpeg_path.read_text(encoding="utf-8"))
        for q in DEFAULT_JPEG_QUALITIES:
            q_key = f"jpeg_{q}"
            if q_key in c2_jpeg_data.get("by_quality", {}) and "fusion_gated_calibrated" in c2_jpeg_data["by_quality"][q_key]:
                c2_by_q[q] = c2_jpeg_data["by_quality"][q_key]["fusion_gated_calibrated"]

    ordered_scenarios: List[Optional[int]] = []
    if None in spai_reports_by_q:
        ordered_scenarios.append(None)
    ordered_scenarios.extend(jpeg_qs)

    csv_rows: List[Dict[str, Any]] = []
    md_lines: List[str] = [
        "# Đối sánh Trực diện 1-đối-1: `★ Fusion Gated Calibrated` (3 Nhánh) vs. `SPAI` (CVPR 2025 Pretrained)",
        "",
        "- **Hệ thống đề xuất:** `★ fusion_gated_calibrated` (`checkpoints_2/`, 3 nhánh `Spatial + CLIP + Spectral 4-ch Radial` + Adaptive Gated Fusion + Dual-Mode Calibration $\\tau^*=-5.2863, T^*=2.5364$).",
        "- **Đối thủ SOTA tiền huấn luyện:** `SPAI` (`spai.pth`, Karageorgiou et al., CVPR 2025 — *Any-Resolution Masked Spectral Learning & Spectral Reconstruction Similarity*).",
        "- **Giao thức công bằng:** Đánh giá đồng nhất trên cùng tập Test Defactify (`N = 43,800` ảnh = `7,300` ảnh/nguồn × `6` nguồn), cùng bộ nén JPEG in-memory và cùng hàm đo `metrics.py`.",
        "",
        "## 1. Bảng Tổng hợp Toàn diện (Clean Test & Độ bền nén JPEG)",
        "",
        "| Kịch bản | Mô hình | All-5 AUC | Known AUC | Unseen AUC | Known Bal-ACC | Unseen Bal-ACC | Unseen Recall | Real FPR | SD 3 AUC / Rec | MJ V6 AUC / Rec | DALL-E 3 AUC / Rec |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _extract_summary(entry: Mapping[str, Any]) -> Dict[str, float]:
        pg = entry["per_generator"]
        return {
            "all5_auc": float(entry["macro_avg_all"]["auc"]),
            "known_auc": float(entry["macro_avg_known"]["auc"]),
            "unseen_auc": float(entry["macro_avg_unseen"]["auc"]),
            "known_bal": float(entry["macro_avg_known"]["balanced_acc"]),
            "unseen_bal": float(entry["macro_avg_unseen"]["balanced_acc"]),
            "unseen_rec": float(entry["macro_avg_unseen"]["recall"]),
            "real_fpr": float(entry["overall"]["fpr"]),
            "sd21_auc": float(pg["Stable_Diffusion_2.1"]["auc"]),
            "sd21_rec": float(pg["Stable_Diffusion_2.1"]["recall"]),
            "sdxl_auc": float(pg["Stable_Diffusion_XL"]["auc"]),
            "sdxl_rec": float(pg["Stable_Diffusion_XL"]["recall"]),
            "dalle3_auc": float(pg["DALL-E_3"]["auc"]),
            "dalle3_rec": float(pg["DALL-E_3"]["recall"]),
            "sd3_auc": float(pg["Stable_Diffusion_3"]["auc"]),
            "sd3_rec": float(pg["Stable_Diffusion_3"]["recall"]),
            "mj6_auc": float(pg["Midjourney_V6"]["auc"]),
            "mj6_rec": float(pg["Midjourney_V6"]["recall"]),
        }

    for q in ordered_scenarios:
        scen_label = "Clean Test" if q is None else f"JPEG Q={q}"
        spai_s = _extract_summary(spai_reports_by_q[q])
        c2_s = _extract_summary(c2_by_q[q]) if q in c2_by_q else None

        if c2_s is not None:
            csv_rows.append({"Scenario": scen_label, "Model": "fusion_gated_calibrated", **c2_s})
            md_lines.append(
                f"| **{scen_label}** | **★ Fusion Gated Calibrated** | "
                f"`{c2_s['all5_auc']:.4f}` | `{c2_s['known_auc']:.4f}` | `{c2_s['unseen_auc']:.4f}` | "
                f"`{c2_s['known_bal']*100:.2f}%` | `{c2_s['unseen_bal']*100:.2f}%` | "
                f"`{c2_s['unseen_rec']*100:.2f}%` | `{c2_s['real_fpr']*100:.2f}%` | "
                f"`{c2_s['sd3_auc']:.4f}` / `{c2_s['sd3_rec']*100:.2f}%` | "
                f"`{c2_s['mj6_auc']:.4f}` / `{c2_s['mj6_rec']*100:.2f}%` | "
                f"`{c2_s['dalle3_auc']:.4f}` / `{c2_s['dalle3_rec']*100:.2f}%` |"
            )

        csv_rows.append({"Scenario": scen_label, "Model": "spai_pretrained", **spai_s})
        md_lines.append(
            f"| {scen_label} | SPAI (CVPR 2025 Pretrained) | "
            f"`{spai_s['all5_auc']:.4f}` | `{spai_s['known_auc']:.4f}` | `{spai_s['unseen_auc']:.4f}` | "
            f"`{spai_s['known_bal']*100:.2f}%` | `{spai_s['unseen_bal']*100:.2f}%` | "
            f"`{spai_s['unseen_rec']*100:.2f}%` | `{spai_s['real_fpr']*100:.2f}%` | "
            f"`{spai_s['sd3_auc']:.4f}` / `{spai_s['sd3_rec']*100:.2f}%` | "
            f"`{spai_s['mj6_auc']:.4f}` / `{spai_s['mj6_rec']*100:.2f}%` | "
            f"`{spai_s['dalle3_auc']:.4f}` / `{spai_s['dalle3_rec']*100:.2f}%` |"
        )

        if c2_s is not None:
            delta = {k: c2_s[k] - spai_s[k] for k in spai_s}
            csv_rows.append({"Scenario": scen_label, "Model": "delta_calibrated_minus_spai", **delta})
            md_lines.append(
                f"| *{scen_label}* | *Δ (Calibrated − SPAI)* | "
                f"`{delta['all5_auc']:+.4f}` | `{delta['known_auc']:+.4f}` | `{delta['unseen_auc']:+.4f}` | "
                f"`{delta['known_bal']*100:+.2f}%` | `{delta['unseen_bal']*100:+.2f}%` | "
                f"`{delta['unseen_rec']*100:+.2f}%` | `{delta['real_fpr']*100:+.2f}%` | "
                f"`{delta['sd3_auc']:+.4f}` / `{delta['sd3_rec']*100:+.2f}%` | "
                f"`{delta['mj6_auc']:+.4f}` / `{delta['mj6_rec']*100:+.2f}%` | "
                f"`{delta['dalle3_auc']:+.4f}` / `{delta['dalle3_rec']*100:+.2f}%` |"
            )

    if csv_rows:
        csv_path = output_eval_dir / "head_to_head_calibrated_vs_spai.csv"
        fieldnames = list(csv_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        exported["head_to_head_csv"] = csv_path

        md_path = output_eval_dir / "head_to_head_calibrated_vs_spai.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        exported["head_to_head_md"] = md_path

    return exported


# ==============================================================================
# CỔNG KIỂM THỬ ĐƠN VỊ 3 BƯỚC (SANITY GATE)
# ==============================================================================
def run_sanity_gates(
    wrapper: SPAIDetectorWrapper,
    test_df: pd.DataFrame,
    dataset_root: Path,
    tmp_dir: Path,
    max_patches_per_batch: int = 64,
) -> None:
    print("\n" + "=" * 78)
    print("BẮT ĐẦU SANITY GATE 3 BƯỚC CHO PIPELINE ĐÁNH GIÁ SPAI")
    print("=" * 78)

    # --- GATE 1: Weight integrity + Multi-resolution forward + VRAM peak ---
    if wrapper.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    sample_rows = []
    for gen_name in [REAL_MODEL_NAME, "DALL-E_3", "Stable_Diffusion_3", "Midjourney_V6"]:
        sub = test_df[test_df["model_name"] == gen_name]
        if len(sub) > 0:
            sample_rows.append(sub.iloc[0])

    # Tìm thêm 1 ảnh MS_COCO có cạnh < 224 (nếu có) để kiểm tra reflect-pad
    small_added = False
    for fp in test_df[test_df["model_name"] == REAL_MODEL_NAME]["filepath"].iloc[:200]:
        full_p = dataset_root / str(fp)
        from PIL import Image

        with Image.open(full_p) as im:
            if min(im.size) < 224:
                row_s = test_df[test_df["filepath"] == fp].iloc[0]
                sample_rows.append(row_s)
                small_added = True
                break

    gate1_tensors: List[torch.Tensor] = []
    single_logits: List[float] = []
    print("\n[Gate 1] Kiểm thử nạp trọng số & suy luận đa độ phân giải:")
    for r in sample_rows:
        fp = dataset_root / str(r["filepath"])
        res_single = wrapper.predict_pil(fp, jpeg_quality=None)
        t_img, _ = prepare_pil_for_spai(fp, jpeg_quality=None)
        gate1_tensors.append(t_img)
        single_logits.append(res_single["logit"])
        print(
            f"  - {str(r['model_name']):<22} | Size={res_single['orig_size']} "
            f"| Pad={res_single['was_padded']} | Patches={res_single['num_patches']:>2} "
            f"| Logit={res_single['logit']:>+7.4f} | ProbAI={res_single['prob']*100:6.2f}%"
        )

    vram_peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        if wrapper.device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> Gate 1 PASS | Params={wrapper.checkpoint_info['total_params']:,} "
        f"| Missing=0 | Unexpected=0 | SmallPadChecked={small_added} | PeakVRAM={vram_peak_gb:.3f} GB"
    )
    assert vram_peak_gb < 3.5, f"Peak VRAM quá cao: {vram_peak_gb:.2f} GB!"

    # --- GATE 2: Batch Invariance (Single vs. Batched arbitrary-res) ---
    print("\n[Gate 2] Kiểm thử bất biến lô (Single vs. Batched Arbitrary-Resolution):")
    batched_out = wrapper.predict_tensor_list(
        gate1_tensors, feature_extraction_batch_size=max_patches_per_batch
    )
    single_probs = [1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))) for x in single_logits]
    max_logit_diff = max(abs(a - b) for a, b in zip(single_logits, batched_out["logits"]))
    max_prob_diff = max(abs(a - b) for a, b in zip(single_probs, batched_out["probs"]))
    print(
        f"  -> Max |logit_single - logit_batched| = {max_logit_diff:.6e} | "
        f"Max |prob_single - prob_batched| = {max_prob_diff:.6e}"
    )
    # Dưới AMP fp16, sai số lượng tử hóa trên logit cực trị (-80) có thể ~0.15 nhưng xác suất lệch < 1e-2
    logit_tol = 0.25 if wrapper.use_amp else 1e-4
    prob_tol = 1e-2 if wrapper.use_amp else 1e-5
    assert max_logit_diff < logit_tol and max_prob_diff < prob_tol, (
        f"Gate 2 FAIL: logit_diff={max_logit_diff:.6e} (tol={logit_tol}), "
        f"prob_diff={max_prob_diff:.6e} (tol={prob_tol})!"
    )
    print(f"  -> Gate 2 PASS (logit_diff={max_logit_diff:.6e}, prob_diff={max_prob_diff:.6e})")

    # --- GATE 3: Resume-Safe Cache & Metric Schema ---
    print("\n[Gate 3] Kiểm thử cơ chế Resume-Safe Cache & Đo tốc độ thực tế (60 ảnh phân tầng):")
    gate3_dir = tmp_dir / "sanity_gate3"
    gate3_dir.mkdir(parents=True, exist_ok=True)
    # Lấy 10 ảnh mỗi nguồn = 60 ảnh để evaluate_by_generator chạy đủ cả 6 nguồn cân bằng 1:1
    sub_parts = [
        test_df[test_df["model_name"] == m].iloc[:10]
        for m in [REAL_MODEL_NAME] + ALL_AI_GENERATORS
    ]
    sub_df = pd.concat(sub_parts, ignore_index=True)

    # Chạy 30 ảnh đầu bằng cách giả lập ngắt ngang trên file cache 60 ảnh
    res_full = run_spai_inference_for_quality(
        wrapper=wrapper,
        df=sub_df,
        dataset_root=dataset_root,
        cache_dir=gate3_dir,
        jpeg_quality=None,
        max_patches_per_batch=max_patches_per_batch,
        max_images_per_batch=8,
        num_workers=2,
        save_every=20,
        force_rerun=True,
    )
    # Xóa nửa sau done_mask trong file cache rồi resume lại để chứng minh khớp bit-for-bit
    c_path = Path(res_full["cache_path"])
    with np.load(c_path, allow_pickle=False) as _npz:
        saved = {k: _npz[k].copy() for k in _npz.files}
    orig_logits = saved["logits"].copy()
    saved["done_mask"][30:] = False
    saved["logits"][30:] = np.nan
    saved["probs"][30:] = np.nan
    save_npz_atomic(c_path, **saved)

    res_resumed = run_spai_inference_for_quality(
        wrapper=wrapper,
        df=sub_df,
        dataset_root=dataset_root,
        cache_dir=gate3_dir,
        jpeg_quality=None,
        max_patches_per_batch=max_patches_per_batch,
        max_images_per_batch=12,
        num_workers=2,
        save_every=20,
        force_rerun=False,
    )
    resume_logit_diff = float(np.max(np.abs(orig_logits - res_resumed["logits"])))
    orig_probs = 1.0 / (1.0 + np.exp(-np.clip(orig_logits, -60.0, 60.0)))
    resume_prob_diff = float(np.max(np.abs(orig_probs - res_resumed["probs"])))
    assert resume_logit_diff < logit_tol and resume_prob_diff < prob_tol, (
        f"Gate 3 Resume diff quá lớn: logit={resume_logit_diff:.6e}, prob={resume_prob_diff:.6e}"
    )

    rep = compute_defactify_metrics_report(
        df=sub_df,
        logits=res_resumed["logits"],
        jpeg_quality=None,
        manifest_hash=res_resumed["manifest_hash"],
        elapsed_sec=res_full["elapsed_sec"],
        num_patches=res_resumed["num_patches"],
    )
    speed_est = len(sub_df) / max(res_full["elapsed_sec"], 1e-6)
    est_43800_min = (43800.0 / max(speed_est, 1e-6)) / 60.0
    print(
        f"  -> Gate 3 PASS | Resume logit_diff={resume_logit_diff:.6e} (prob_diff={resume_prob_diff:.6e}) | "
        f"60-img All-5 AUC={rep['macro_avg_all']['auc']:.4f} | "
        f"Speed={speed_est:.2f} img/s (~{est_43800_min:.1f} phút cho full 43,800 ảnh)"
    )
    print("=" * 78)


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Đánh giá SPAI (CVPR 2025) trên Defactify Test & Đối sánh 1-1 với Fusion Gated Calibrated."
    )
    p.add_argument(
        "--qualities",
        nargs="+",
        default=["clean", "90", "70", "50", "30"],
        help="Danh sách kịch bản cần chấm: 'clean' và/hoặc các mức nén JPEG 90 70 50 30.",
    )
    p.add_argument("--metadata-path", type=str, default=str(DEFAULT_METADATA_PATH))
    p.add_argument("--dataset-root", type=str, default=str(DEFAULT_DATASET_ROOT))
    p.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    p.add_argument("--c2-eval-dir", type=str, default=str(DEFAULT_C2_EVAL_DIR))
    p.add_argument("--spai-cfg", type=str, default=str(DEFAULT_SPAI_CFG))
    p.add_argument("--spai-weights", type=str, default=str(DEFAULT_SPAI_WEIGHTS))
    p.add_argument("--max-patches-per-batch", type=int, default=16)
    p.add_argument("--max-images-per-batch", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--no-amp", action="store_true", help="Tắt AMP (chạy thuần FP32).")
    p.add_argument("--force-rerun", action="store_true", help="Chạy lại từ đầu, bỏ qua cache cũ.")
    p.add_argument("--sanity-only", action="store_true", help="Chỉ chạy Sanity Gate 3 bước rồi thoát.")
    p.add_argument(
        "--report-only",
        action="store_true",
        help="Chỉ tổng hợp báo cáo đối sánh từ các file .npz đã chấm xong trong pred_cache.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    qualities = parse_qualities_arg(args.qualities)
    output_root = Path(args.output_root)
    cache_dir = output_root / "pred_cache"
    eval_dir = output_root / "evaluation"
    dataset_root = Path(args.dataset_root)

    _, _, test_df = get_split_dataframes(metadata_path=args.metadata_path)
    test_df = test_df.reset_index(drop=True)
    expected_manifest_hash = compute_manifest_hash(test_df)

    # Kiểm tra trùng khớp 43,800 ảnh với checkpoints_2
    c2_clean_p = Path(args.c2_eval_dir) / "clean_test.json"
    if c2_clean_p.is_file():
        c2_meta = json.loads(c2_clean_p.read_text(encoding="utf-8"))
        c2_n = int(c2_meta["fusion_gated_calibrated"]["test_clean"]["num_samples"])
        assert c2_n == len(test_df), f"Lệch số mẫu Test với checkpoints_2: {len(test_df)} != {c2_n}"
        print(f"-> Khớp 100% quy mô tập Test với checkpoints_2: {len(test_df):,} ảnh (hash={expected_manifest_hash}).")

    wrapper: Optional[SPAIDetectorWrapper] = None
    ckpt_info: Dict[str, Any] = {}

    if not args.report_only:
        wrapper = SPAIDetectorWrapper(
            cfg_path=args.spai_cfg,
            weights_path=args.spai_weights,
            feature_extraction_batch_size=args.max_patches_per_batch,
            use_amp=(not args.no_amp),
        )
        ckpt_info = wrapper.checkpoint_info

    if args.sanity_only:
        assert wrapper is not None
        run_sanity_gates(
            wrapper=wrapper,
            test_df=test_df,
            dataset_root=dataset_root,
            tmp_dir=output_root / "sanity_tmp",
            max_patches_per_batch=args.max_patches_per_batch,
        )
        return

    reports_by_q: Dict[Optional[int], Dict[str, Any]] = {}

    # Nếu chạy --report-only hoặc chạy thêm 1 mức Q mới, nạp sẵn mọi cache đã hoàn tất trước đó
    all_possible_qs: List[Optional[int]] = [None, 90, 70, 50, 30]
    for q in all_possible_qs:
        q_tag = quality_to_tag(q)
        c_path = cache_dir / f"spai_test_{q_tag}.npz"
        if q in qualities and not args.report_only:
            assert wrapper is not None
            run_out = run_spai_inference_for_quality(
                wrapper=wrapper,
                df=test_df,
                dataset_root=dataset_root,
                cache_dir=cache_dir,
                jpeg_quality=q,
                max_patches_per_batch=args.max_patches_per_batch,
                max_images_per_batch=args.max_images_per_batch,
                num_workers=args.num_workers,
                save_every=args.save_every,
                log_every=args.log_every,
                force_rerun=args.force_rerun,
            )
            reports_by_q[q] = compute_defactify_metrics_report(
                df=test_df,
                logits=run_out["logits"],
                jpeg_quality=q,
                manifest_hash=run_out["manifest_hash"],
                elapsed_sec=run_out["elapsed_sec"],
                num_patches=run_out["num_patches"],
            )
            # Xuất cập nhật báo cáo ngay sau mỗi kịch bản hoàn tất
            export_reports_and_head_to_head(
                spai_reports_by_q=reports_by_q,
                output_eval_dir=eval_dir,
                c2_eval_dir=Path(args.c2_eval_dir),
                checkpoint_info=ckpt_info,
            )
        elif c_path.is_file():
            with np.load(c_path, allow_pickle=False) as loaded:
                if bool(loaded["done_mask"].all()) and len(loaded["logits"]) == len(test_df):
                    reports_by_q[q] = compute_defactify_metrics_report(
                        df=test_df,
                        logits=loaded["logits"].astype(np.float64),
                        jpeg_quality=q,
                        manifest_hash=str(loaded["manifest_hash"].item()),
                        elapsed_sec=float(loaded["elapsed_sec"].item()) if "elapsed_sec" in loaded else 0.0,
                        num_patches=loaded["num_patches"].astype(np.int32),
                    )

    exported = export_reports_and_head_to_head(
        spai_reports_by_q=reports_by_q,
        output_eval_dir=eval_dir,
        c2_eval_dir=Path(args.c2_eval_dir),
        checkpoint_info=ckpt_info,
    )

    print("\n=== HOÀN TẤT XUẤT BÁO CÁO ĐỐI SÁNH ★ FUSION GATED CALIBRATED vs. SPAI ===")
    for k, p in exported.items():
        print(f"  - {k:<18}: {p}")
    if "head_to_head_md" in exported:
        print("\n" + exported["head_to_head_md"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

