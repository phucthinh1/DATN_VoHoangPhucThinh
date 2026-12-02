# -*- coding: utf-8 -*-
"""
code/system/spai_eval/spai_wrapper.py
Đồ án tốt nghiệp: Phát hiện ảnh do AI sinh (Defactify Dataset)

Bộ bọc mô hình tiền huấn luyện SPAI (Karageorgiou et al., CVPR 2025 —
"Any-Resolution AI-Generated Image Detection by Spectral Learning", mever-team/spai).

Nguyên tắc kỹ thuật & Công bằng đối sánh:
1. Nạp đúng kiến trúc `PatchBasedMFViT` từ `external_baselines/spai/configs/spai.yaml`
   và kiểm định khớp 100% state_dict từ `external_baselines/spai/weights/spai.pth`.
2. Giữ nguyên chuẩn đầu vào Any-Resolution của SPAI:
   - Không resize làm hỏng phổ tần số.
   - Đệm gương phản xạ (reflect pad) chỉ khi W < 224 hoặc H < 224 (tương đương
     `A.PadIfNeeded(min_height=224, min_width=224)` với `BORDER_REFLECT_101`).
   - Đưa pixel RGB về tensor float32 miền `[0.0, 1.0]` (`REQUIRED_NORMALIZATION="positive_0_1"`).
3. Đồng nhất 100% quy trình đọc ảnh EXIF/Alpha và nén JPEG trong RAM bằng chính
   `CommonProcess` từ `pre_processing_for_all.py` để so sánh công bằng tuyệt đối với
   mô-đun `fusion_gated_calibrated`.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = CURRENT_DIR.parent
CODE_DIR = SYSTEM_DIR.parent
ROOT_DIR = CODE_DIR.parent
PREPROC_DIR = CODE_DIR / "pre_processing" / "pre_processing_all_and_branchs"

SPAI_REPO_DIR = ROOT_DIR / "external_baselines" / "spai"
DEFAULT_SPAI_CFG = SPAI_REPO_DIR / "configs" / "spai.yaml"
DEFAULT_SPAI_WEIGHTS = SPAI_REPO_DIR / "weights" / "spai.pth"

for _p in (str(PREPROC_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pre_processing_for_all import CommonProcess


def _ensure_spai_importable(repo_dir: Path) -> None:
    """
    Đưa repo chính thức `mever-team/spai` vào `sys.path` một cách an toàn.
    Nếu `clip` (OpenAI CLIP) chưa cài trong venv, tạo stub tối giản chỉ để
    `spai.models.backbones` không báo lỗi import khi SPAI đang chạy backbone `mfm`.
    """
    repo_str = str(repo_dir.resolve())
    if not repo_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy mã nguồn SPAI tại: {repo_dir}. "
            "Hãy clone https://github.com/mever-team/spai.git vào thư mục này."
        )
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    if "clip" not in sys.modules:
        try:
            import clip  # noqa: F401
        except ImportError:
            stub = types.ModuleType("clip")

            def _missing_clip(*args: Any, **kwargs: Any) -> Any:
                raise ImportError(
                    "OpenAI `clip` không được cài đặt; chỉ cần khi MODEL_WEIGHTS='clip', "
                    "không cần cho SPAI chuẩn (MODEL_WEIGHTS='mfm')."
                )

            stub.load = _missing_clip  # type: ignore[attr-defined]
            sys.modules["clip"] = stub


def compute_num_patches(
    height: int,
    width: int,
    patch_size: int = 224,
    stride: int = 224,
    min_patches: int = 4,
) -> int:
    """
    Tính chính xác số ô 224x224 mà `PatchBasedMFViT` sẽ trích xuất cho ảnh kích thước (H, W)
    sau khi đã đảm bảo H >= patch_size và W >= patch_size.
    """
    eff_h = max(int(height), int(patch_size))
    eff_w = max(int(width), int(patch_size))
    nh = (eff_h - patch_size) // stride + 1
    nw = (eff_w - patch_size) // stride + 1
    n = nh * nw
    if n < min_patches:
        return 5  # PatchBasedMFViT tự động chuyển sang torchvision five_crop (4 góc + 1 tâm)
    return int(n)


def load_rgb_image_canonical(
    img_input: Union[str, os.PathLike, Image.Image],
    alpha_bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    Đọc ảnh và chuẩn hóa EXIF + Alpha -> RGB giống hệt `CommonProcess._load_and_normalize_image`.
    """
    if isinstance(img_input, Image.Image):
        raw_img = img_input
        img = ImageOps.exif_transpose(raw_img)
        has_alpha = (
            img.mode in ("RGBA", "LA", "RGBa", "La")
            or (img.mode == "P" and "transparency" in img.info)
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, alpha_bg_color + (255,))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        elif img is raw_img:
            img = img.copy()
        return img

    path = Path(img_input)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {path}")
    with Image.open(path) as raw_img:
        raw_img.load()
        img = ImageOps.exif_transpose(raw_img)
        has_alpha = (
            img.mode in ("RGBA", "LA", "RGBa", "La")
            or (img.mode == "P" and "transparency" in img.info)
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, alpha_bg_color + (255,))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        else:
            img = img.copy()
        return img


def prepare_pil_for_spai(
    img_input: Union[str, os.PathLike, Image.Image],
    *,
    jpeg_quality: Optional[int] = None,
    min_size: int = 224,
    patch_size: int = 224,
    stride: int = 224,
    min_patches: int = 4,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Chuẩn bị 1 ảnh đầu vào cho SPAI theo đúng chuẩn Any-Resolution:
    1. Chuẩn hóa EXIF + RGB giống hệt hệ thống 3 nhánh.
    2. Nếu `jpeg_quality` khác None: nén JPEG trong RAM bằng đúng
       `CommonProcess._apply_jpeg_compression(img, quality=jpeg_quality)`.
    3. Giữ nguyên độ phân giải gốc (không resize); chỉ đệm gương phản xạ nếu W < 224 hoặc H < 224.
    4. Chuyển sang tensor float32 dạng `(3, H, W)` với giá trị pixel trong `[0.0, 1.0]`.

    Returns:
        (tensor_chw, meta_dict)
    """
    img = load_rgb_image_canonical(img_input)
    orig_w, orig_h = img.size

    if jpeg_quality is not None:
        img = CommonProcess._apply_jpeg_compression(img, quality=int(jpeg_quality))

    padded_img, was_padded, pad_info = CommonProcess._reflect_pad_if_needed(img, int(min_size))
    eff_w, eff_h = padded_img.size

    arr = np.asarray(padded_img, dtype=np.float32) / 255.0  # (H, W, 3) in [0, 1]
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))  # (3, H, W)
    n_patches = compute_num_patches(
        eff_h,
        eff_w,
        patch_size=patch_size,
        stride=stride,
        min_patches=min_patches,
    )
    meta = {
        "orig_size": (orig_w, orig_h),
        "eff_size": (eff_w, eff_h),
        "was_padded": bool(was_padded),
        "padding": pad_info,
        "jpeg_quality": None if jpeg_quality is None else int(jpeg_quality),
        "num_patches": int(n_patches),
    }
    return tensor, meta


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class SPAIDetectorWrapper:
    """
    Bộ bọc suy luận chuẩn hóa cho mô hình tiền huấn luyện SPAI (CVPR 2025).
    """

    def __init__(
        self,
        cfg_path: Union[str, Path] = DEFAULT_SPAI_CFG,
        weights_path: Union[str, Path] = DEFAULT_SPAI_WEIGHTS,
        repo_dir: Union[str, Path] = SPAI_REPO_DIR,
        device: Optional[Union[str, torch.device]] = None,
        feature_extraction_batch_size: int = 16,
        use_amp: bool = True,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.cfg_path = Path(cfg_path).resolve()
        self.weights_path = Path(weights_path).resolve()

        if not self.cfg_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy cấu hình SPAI tại: {self.cfg_path}")
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số SPAI tại: {self.weights_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.feature_extraction_batch_size = int(feature_extraction_batch_size)
        self.use_amp = bool(use_amp) and (self.device.type == "cuda")
        if amp_dtype is not None:
            self.amp_dtype = amp_dtype
        elif self.use_amp:
            # Ưu tiên float16 (khớp chuẩn APEX O2 của bài báo SPAI, giữ 10 bit định trị cho
            # phép đo Spectral Reconstruction Similarity — tránh suy hao độ chính xác của bfloat16)
            self.amp_dtype = torch.float16
        else:
            self.amp_dtype = torch.float32

        _ensure_spai_importable(self.repo_dir)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            from spai.config import get_config
            from spai.models import build_cls_model

        self.config = get_config(
            {
                "cfg": str(self.cfg_path),
                "pretrained": str(self.weights_path),
                "opts": [
                    ("MODEL.FEATURE_EXTRACTION_BATCH", str(self.feature_extraction_batch_size)),
                ],
            }
        )
        self.patch_size: int = int(self.config.DATA.IMG_SIZE)
        self.patch_stride: int = int(self.config.MODEL.PATCH_VIT.PATCH_STRIDE)
        self.min_patches: int = int(self.config.MODEL.PATCH_VIT.MINIMUM_PATCHES)

        self.model = build_cls_model(self.config)
        self.checkpoint_info = self._load_weights_strict(self.weights_path)
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_weights_strict(self, weights_path: Path) -> Dict[str, Any]:
        """
        Nạp checkpoint `spai.pth` và kiểm chứng 100% tính toàn vẹn của state_dict.
        """
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
            ckpt_epoch = ckpt.get("epoch", None)
        elif isinstance(ckpt, dict):
            state_dict = ckpt
            ckpt_epoch = None
        else:
            raise ValueError(f"Định dạng checkpoint SPAI không hợp lệ: {type(ckpt)}")

        # Xử lý trường hợp hiếm có tiền tố 'module.' từ DDP
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {
                (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
            }

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if len(missing) > 0 or len(unexpected) > 0:
            raise RuntimeError(
                f"Trọng số SPAI không khớp 100% kiến trúc!\n"
                f"  Missing keys ({len(missing)}): {missing[:10]}\n"
                f"  Unexpected keys ({len(unexpected)}): {unexpected[:10]}"
            )

        total_params = sum(p.numel() for p in self.model.parameters())
        del ckpt
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "weights_path": str(weights_path),
            "checkpoint_epoch": ckpt_epoch,
            "total_params": int(total_params),
            "missing_keys": 0,
            "unexpected_keys": 0,
        }

    def predict_tensor_list(
        self,
        tensors: Sequence[torch.Tensor],
        feature_extraction_batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Suy luận 1 lô ảnh đa độ phân giải (hoặc cùng độ phân giải) với gom patch tự động.

        Args:
            tensors: Danh sách tensor `(3, H_i, W_i)` hoặc `(1, 3, H_i, W_i)` trong `[0, 1]`.
            feature_extraction_batch_size: Số ô 224x224 tối đa chạy song song qua MFViT.

        Returns:
            Dict gồm `logits` (List[float]), `probs` (List[float]), `num_patches` (List[int]).
        """
        if len(tensors) == 0:
            return {"logits": [], "probs": [], "num_patches": []}

        febs = (
            self.feature_extraction_batch_size
            if feature_extraction_batch_size is None
            else int(feature_extraction_batch_size)
        )

        img_list: List[torch.Tensor] = []
        n_patches_list: List[int] = []
        for t in tensors:
            if t.ndim == 3:
                t4 = t.unsqueeze(0)
            elif t.ndim == 4 and t.size(0) == 1:
                t4 = t
            else:
                raise ValueError(f"Tensor đầu vào phải có shape (3, H, W) hoặc (1, 3, H, W), nhận: {tuple(t.shape)}")
            _, _, h, w = t4.shape
            n_patches_list.append(
                compute_num_patches(
                    h,
                    w,
                    patch_size=self.patch_size,
                    stride=self.patch_stride,
                    min_patches=self.min_patches,
                )
            )
            img_list.append(t4.to(self.device, non_blocking=True))

        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    logits_t = self.model(img_list, feature_extraction_batch_size=febs)
            else:
                logits_t = self.model(img_list, feature_extraction_batch_size=febs)

        logits_np = logits_t.detach().float().view(-1).cpu().numpy()
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))

        return {
            "logits": [float(v) for v in logits_np],
            "probs": [float(v) for v in probs_np],
            "num_patches": n_patches_list,
        }

    def predict_pil(
        self,
        img_input: Union[str, os.PathLike, Image.Image],
        jpeg_quality: Optional[int] = None,
        feature_extraction_batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Suy luận 1 ảnh lẻ (đường dẫn hoặc `PIL.Image`), phục vụ `predict_single.ipynb`
        và kiểm thử đơn vị.
        """
        tensor, meta = prepare_pil_for_spai(
            img_input,
            jpeg_quality=jpeg_quality,
            min_size=self.patch_size,
            patch_size=self.patch_size,
            stride=self.patch_stride,
            min_patches=self.min_patches,
        )
        out = self.predict_tensor_list([tensor], feature_extraction_batch_size=feature_extraction_batch_size)
        logit = float(out["logits"][0])
        prob = _stable_sigmoid(logit)
        return {
            "logit": logit,
            "prob": prob,
            "num_patches": int(out["num_patches"][0]),
            **meta,
        }


if __name__ == "__main__":
    print("=== Kiểm tra nhanh SPAIDetectorWrapper ===")
    wrapper = SPAIDetectorWrapper()
    print(f"Device       : {wrapper.device} | AMP={wrapper.use_amp} ({wrapper.amp_dtype})")
    print(f"Checkpoint   : {wrapper.checkpoint_info}")
    dummy = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8), mode="RGB")
    res = wrapper.predict_pil(dummy)
    print(f"Dummy 512x512: logit={res['logit']:+.4f}, prob={res['prob']*100:.2f}%, patches={res['num_patches']}")

