# -*- coding: utf-8 -*-
"""
code/system/spai_eval/__init__.py
Gói tích hợp & đánh giá đối sánh độc lập phương pháp tiền huấn luyện SPAI (CVPR 2025)
với mô-đun dung hợp & phân loại 3 nhánh `fusion_gated_calibrated`.
"""

from .spai_wrapper import (
    DEFAULT_SPAI_CFG,
    DEFAULT_SPAI_WEIGHTS,
    SPAI_REPO_DIR,
    SPAIDetectorWrapper,
    compute_num_patches,
    prepare_pil_for_spai,
)

__all__ = [
    "SPAI_REPO_DIR",
    "DEFAULT_SPAI_CFG",
    "DEFAULT_SPAI_WEIGHTS",
    "SPAIDetectorWrapper",
    "compute_num_patches",
    "prepare_pil_for_spai",
]

