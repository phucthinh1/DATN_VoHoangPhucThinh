# -*- coding: utf-8 -*-
"""
code/system/benchmarks/prepare_genimage_eval.py

Trích xuất tập đánh giá Cross-Dataset Benchmark 1: GenImage (8 bộ sinh + ImageNet)
từ repository `nebula/GenImage-arrow` (data/test/*) về ổ D: (`D:/nam_4/DATN/dataset/GenImage_eval`).

Ưu điểm thiết kế:
- Stream trực tiếp từng `.arrow` IPC stream shard qua HTTP (`requests` + `pyarrow.ipc.open_stream`),
  KHÔNG ghi cache vào `C:\\` và KHÔNG cần tải hết 25.5 GB nếu chạy chế độ cân bằng phân tầng (`--per-class 1000`).
- Với `--per-class 1000` (mặc định: 1,000 Real ImageNet + 1,000 AI mỗi bộ sinh = 16,000 ảnh):
  + Ảnh thật (`ImageNet val`): lấy rải từ shard 0 (`stride=2`, `ILSVRC2012_val` đã tráo ngẫu nhiên trên 1,000 lớp).
  + Ảnh AI (`ADM, BigGAN, Midjourney, VQDM, GLIDE, SD v1.4, SD v1.5, Wukong`): lấy rải đều qua các shard
    chứa `label=1` để phủ rộng dải lớp `000..999` của ImageNet.
- Kiểm tra toàn vẹn giải mã `PIL.Image` (không lỗi file), lưu đúng định dạng ảnh gốc (`.png`/`.jpg`/`.JPEG`),
  hỗ trợ resume an toàn và xuất `manifest.csv` + `dataset_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.ipc as ipc
import requests
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

HF_BASE = "https://huggingface.co/datasets/nebula/GenImage-arrow/resolve/main/data/test"
DEFAULT_OUT_DIR = Path(r"D:\nam_4\DATN\dataset\GenImage_eval")

# (folder_on_hf, canonical_display_name, total_shards, ai_shards_for_stratified)
GENIMAGE_SPECS: List[Tuple[str, str, int, List[Tuple[int, int]]]] = [
    # (hf_name, canonical_name, total_shards, [(shard_idx, target_ai_quota), ...])
    ("ADM", "ADM", 3, [(1, 300), (2, 700)]),
    ("BigGAN", "BigGAN", 2, [(1, 1000)]),
    ("VQDM", "VQDM", 3, [(1, 300), (2, 700)]),
    ("glide", "GLIDE", 3, [(1, 300), (2, 700)]),
    ("stable_diffusion_v_1_4", "SD_v1.4", 8, [(2, 200), (3, 200), (5, 200), (6, 200), (7, 200)]),
    ("stable_diffusion_v_1_5", "SD_v1.5", 10, [(2, 200), (4, 200), (6, 200), (8, 200), (9, 200)]),
    ("wukong", "Wukong", 8, [(2, 200), (3, 200), (5, 200), (6, 200), (7, 200)]),
    ("Midjourney", "Midjourney", 19, [(2, 170), (5, 170), (8, 170), (11, 170), (14, 160), (17, 160)]),
]


class HTTPStreamReader(io.RawIOBase):
    """Stream wrapper có `readinto()` để `pyarrow.ipc.open_stream` đọc trực tiếp HTTP response."""

    def __init__(self, resp: requests.Response, chunk_size: int = 131072) -> None:
        self._iter = resp.iter_content(chunk_size=chunk_size)
        self._buf = bytearray()
        self._eof = False
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        n = len(b)
        while len(self._buf) < n and not self._eof:
            try:
                chunk = next(self._iter)
                if chunk:
                    self._buf.extend(chunk)
                    self.bytes_read += len(chunk)
            except StopIteration:
                self._eof = True
        k = min(n, len(self._buf))
        if k > 0:
            b[:k] = self._buf[:k]
            del self._buf[:k]
        return k


def _safe_ext_from_path(raw_path: str, img_bytes: bytes) -> str:
    ext = Path(raw_path).suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        return ext
    if img_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return ".jpg"


def _verify_and_save_image(img_bytes: bytes, dest: Path) -> Tuple[int, int]:
    """Giải mã kiểm chứng ảnh RGB hợp lệ và ghi nguyên byte gốc xuống ổ D:."""
    with Image.open(io.BytesIO(img_bytes)) as im:
        im.load()
        w, h = im.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Kích thước ảnh không hợp lệ: {(w, h)}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(img_bytes)
    os.replace(tmp, dest)
    return int(w), int(h)


def _extract_ai_class_id(canon_gen: str, orig_path: str) -> str:
    """Trích xuất mã lớp ImageNet (000..999) từ tên file AI của GenImage."""
    fname = Path(orig_path).name
    parts = fname.split("_")
    if canon_gen in ("VQDM", "GLIDE") and len(parts) >= 5:
        return parts[4]
    return parts[0]


def stream_shard_samples(
    *,
    hf_gen: str,
    canon_gen: str,
    shard_idx: int,
    total_shards: int,
    target_label: int,
    quota: int,
    stride: int,
    out_dir: Path,
    existing_records: Dict[str, Dict[str, Any]],
    seen_classes: Optional[set[str]] = None,
    timeout_sec: int = 60,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Stream 1 shard của `hf_gen`, lọc đúng `target_label` (0=real, 1=ai) với bước nhảy `stride`
    (hoặc lấy tối đa 1 ảnh / lớp ImageNet nếu truyền `seen_classes`)."""
    shard_name = f"data-{shard_idx:05d}-of-{total_shards:05d}.arrow"
    url = f"{HF_BASE}/{hf_gen}/{shard_name}"
    cls_folder = "nature" if target_label == 0 else "ai"
    collected: List[Dict[str, Any]] = []

    if quota <= 0:
        return collected

    for attempt in range(1, max_retries + 1):
        collected_this_try: List[Dict[str, Any]] = []
        added_classes_this_try: set[str] = set()
        seen_target_rows = 0
        try:
            with requests.get(url, stream=True, timeout=timeout_sec) as resp:
                resp.raise_for_status()
                raw_stream = HTTPStreamReader(resp)
                buf_stream = io.BufferedReader(raw_stream, buffer_size=524288)
                reader = ipc.open_stream(buf_stream)

                while len(collected_this_try) < quota:
                    try:
                        batch = reader.read_next_batch()
                    except StopIteration:
                        break
                    labels = batch.column("label").to_pylist()
                    # Bo qua nhanh batch khong chua nhan can lay
                    if target_label not in labels:
                        continue

                    paths = batch.column("image_path").to_pylist()
                    img_col = batch.column("image")
                    for i, lbl in enumerate(labels):
                        if int(lbl) != target_label:
                            continue
                        orig_path = str(paths[i])
                        if seen_classes is not None and target_label == 1:
                            cid = _extract_ai_class_id(canon_gen, orig_path)
                            if cid in seen_classes or cid in added_classes_this_try:
                                seen_target_rows += 1
                                continue
                            added_classes_this_try.add(cid)
                            seen_target_rows += 1
                        else:
                            if seen_target_rows % stride != 0:
                                seen_target_rows += 1
                                continue
                            seen_target_rows += 1

                        raw_bytes = img_col[i].as_py()
                        ext = _safe_ext_from_path(orig_path, raw_bytes)
                        stem = Path(orig_path).stem
                        safe_stem = "".join(c if (c.isalnum() or c in "_-") else "_" for c in stem)[:80]
                        rel_path = f"images/{canon_gen}/{cls_folder}/s{shard_idx:02d}_{seen_target_rows:05d}_{safe_stem}{ext}"
                        full_path = out_dir / rel_path

                        if rel_path in existing_records and full_path.is_file() and full_path.stat().st_size > 0:
                            rec = dict(existing_records[rel_path])
                        else:
                            w, h = _verify_and_save_image(raw_bytes, full_path)
                            rec = {
                                "subset": canon_gen,
                                "hf_generator": hf_gen,
                                "label": int(target_label),
                                "label_name": "real" if target_label == 0 else "ai",
                                "relpath": rel_path.replace("\\", "/"),
                                "orig_path": orig_path,
                                "shard_idx": int(shard_idx),
                                "width": w,
                                "height": h,
                            }
                        collected_this_try.append(rec)
                        if len(collected_this_try) >= quota:
                            break
            if seen_classes is not None:
                seen_classes.update(added_classes_this_try)
            collected = collected_this_try
            mb = raw_stream.bytes_read / 1e6
            print(
                f"  [{canon_gen:<10}][{cls_folder:<6}][s{shard_idx:02d}/{total_shards:02d}] "
                f"lay {len(collected)}/{quota} anh | stream={mb:.1f} MB",
                flush=True,
            )
            return collected
        except Exception as exc:
            print(
                f"  [WARN][{canon_gen}][s{shard_idx:02d}] lan {attempt}/{max_retries}: {exc}",
                flush=True,
            )
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)
    return collected


def build_shard_plan(per_class: int, total_shards: int, default_ai_plan: Sequence[Tuple[int, int]]) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Trả về `(real_plan, ai_plan)` với phần tử `(shard_idx, quota, stride)`."""
    if per_class <= 0:
        # Full mode: quet toan bo shard voi stride=1
        real_p = [(s, 999999, 1) for s in range(total_shards)]
        ai_p = [(s, 999999, 1) for s in range(total_shards)]
        return real_p, ai_p

    # Real (ImageNet val da xao ngau nhien tren 1000 lop): lay tu shard 0, du phong shard 1
    real_stride = 1 if per_class <= 20 else 2
    real_p = [(0, per_class, real_stride), (1, per_class, 1)]

    # AI: chia theo ti le chuan `default_ai_plan` (tong = 1000), co gian theo `per_class`
    scale = per_class / 1000.0
    ai_p: List[Tuple[int, int, int]] = []
    assigned = 0
    for idx, (sh, base_q) in enumerate(default_ai_plan):
        if idx == len(default_ai_plan) - 1:
            q = max(0, per_class - assigned)
        else:
            q = max(1 if per_class >= len(default_ai_plan) else 0, int(round(base_q * scale)))
            q = min(q, per_class - assigned)
        assigned += q
        if q > 0:
            if total_shards == 2:
                st = 1 if per_class <= 20 else 5
            elif total_shards == 3:
                st = 1 if per_class <= 20 else 4
            elif total_shards >= 15:
                st = 1
            else:
                st = 1 if per_class <= 500 else 2
            ai_p.append((sh, q, st))
    return real_p, ai_p


def load_existing_manifest(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    if not manifest_path.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["relpath"]] = {
                "subset": row["subset"],
                "hf_generator": row["hf_generator"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "relpath": row["relpath"],
                "orig_path": row["orig_path"],
                "shard_idx": int(row["shard_idx"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
            }
    return out


def save_manifest_and_summary(records: List[Dict[str, Any]], out_dir: Path) -> None:
    manifest_path = out_dir / "manifest.csv"
    tmp_csv = manifest_path.with_suffix(".csv.tmp")
    cols = ["sample_idx", "subset", "hf_generator", "label", "label_name", "relpath", "orig_path", "shard_idx", "width", "height"]
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for idx, rec in enumerate(records):
            row = dict(rec)
            row["sample_idx"] = idx
            w.writerow(row)
    os.replace(tmp_csv, manifest_path)

    counts: Dict[str, Dict[str, int]] = {}
    for r in records:
        sub = r["subset"]
        counts.setdefault(sub, {"real": 0, "ai": 0, "total": 0})
        counts[sub][r["label_name"]] += 1
        counts[sub]["total"] += 1
    summary = {
        "source": "nebula/GenImage-arrow (data/test/*)",
        "total_images": len(records),
        "per_subset": counts,
    }
    tmp_js = (out_dir / "dataset_summary.json").with_suffix(".json.tmp")
    with tmp_js.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    os.replace(tmp_js, out_dir / "dataset_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tai va trich xuat tap danh gia GenImage (8 bo sinh + ImageNet) ve D:")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--per-class",
        type=int,
        default=1000,
        help="So anh moi lop (Real / AI) cho moi bo sinh. Mac dinh 1000 (-> 16,000 anh). Dat 0 de lay FULL 100,000 anh.",
    )
    parser.add_argument("--generators", nargs="*", default=None, help="Loc danh sach bo sinh (vd: ADM BigGAN)")
    parser.add_argument(
        "--class-balanced",
        action="store_true",
        help="Quet toan bo shard AI de lay dung 1 anh/lop ImageNet (phu du 1,000/1,000 lop cho moi bo sinh).",
    )
    parser.add_argument("--force-ai", action="store_true", help="Bo qua cache AI cu va tai lai nhanh AI (giu nguyen Real).")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = load_existing_manifest(out_dir / "manifest.csv")
    print(f"[GENIMAGE PREP] Thu muc dich: {out_dir} | per_class={args.per_class} | cache cu={len(existing)} anh", flush=True)

    selected_specs = GENIMAGE_SPECS
    if args.generators:
        wanted = {g.lower() for g in args.generators}
        selected_specs = [s for s in GENIMAGE_SPECS if s[0].lower() in wanted or s[1].lower() in wanted]

    all_records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for hf_gen, canon_gen, total_shards, ai_default in selected_specs:
        print(f"\n=== [{canon_gen}] ({hf_gen}, {total_shards} shards) ===", flush=True)
        real_plan, ai_plan = build_shard_plan(args.per_class, total_shards, ai_default)

        # Check if already complete in existing manifest
        prev_real = [r for r in existing.values() if r["subset"] == canon_gen and r["label"] == 0 and (out_dir / r["relpath"]).is_file()]
        prev_ai = [r for r in existing.values() if r["subset"] == canon_gen and r["label"] == 1 and (out_dir / r["relpath"]).is_file()]

        target_n = args.per_class if args.per_class > 0 else (8000 if hf_gen == "stable_diffusion_v_1_5" else 6000)

        if len(prev_real) >= target_n:
            gen_real = prev_real[:target_n]
            print(f"  [{canon_gen}][nature] Da du {len(gen_real)} anh tu cache, bo qua tai.", flush=True)
        else:
            gen_real = []
            for sh_idx, sh_quota, st in real_plan:
                need = target_n - len(gen_real)
                if need <= 0:
                    break
                got = stream_shard_samples(
                    hf_gen=hf_gen,
                    canon_gen=canon_gen,
                    shard_idx=sh_idx,
                    total_shards=total_shards,
                    target_label=0,
                    quota=min(sh_quota, need),
                    stride=st,
                    out_dir=out_dir,
                    existing_records=existing,
                )
                gen_real.extend(got)

        if len(prev_ai) >= target_n and not args.force_ai:
            gen_ai = prev_ai[:target_n]
            print(f"  [{canon_gen}][ai    ] Da du {len(gen_ai)} anh tu cache, bo qua tai.", flush=True)
        elif args.class_balanced and args.per_class > 0:
            gen_ai = []
            seen_rel: set[str] = set()
            seen_cls: set[str] = set()
            # Bo qua shard 0 (luon la nature); quet tu shard 1 den het de phu du 1000/1000 lop ImageNet
            ai_shards_all = list(range(1, total_shards))
            for sh_idx in ai_shards_all:
                need = target_n - len(gen_ai)
                if need <= 0:
                    break
                got = stream_shard_samples(
                    hf_gen=hf_gen,
                    canon_gen=canon_gen,
                    shard_idx=sh_idx,
                    total_shards=total_shards,
                    target_label=1,
                    quota=need,
                    stride=1,
                    out_dir=out_dir,
                    existing_records=existing,
                    seen_classes=seen_cls,
                )
                for rec in got:
                    if rec["relpath"] not in seen_rel:
                        seen_rel.add(rec["relpath"])
                        gen_ai.append(rec)
            print(f"  [{canon_gen}][ai    ] Class-balanced: {len(gen_ai)} anh / {len(seen_cls)} lop ImageNet duy nhat.", flush=True)
        else:
            gen_ai = []
            seen_rel: set[str] = set()
            for sh_idx, sh_quota, st in ai_plan:
                need = target_n - len(gen_ai)
                if need <= 0:
                    break
                got = stream_shard_samples(
                    hf_gen=hf_gen,
                    canon_gen=canon_gen,
                    shard_idx=sh_idx,
                    total_shards=total_shards,
                    target_label=1,
                    quota=min(sh_quota, need),
                    stride=st,
                    out_dir=out_dir,
                    existing_records=existing,
                )
                for rec in got:
                    if rec["relpath"] not in seen_rel:
                        seen_rel.add(rec["relpath"])
                        gen_ai.append(rec)

            # Fallback bu thieu neu shard it hon du kien (vi du BigGAN/Midjourney)
            if len(gen_ai) < target_n:
                used = {sh for sh, _, _ in ai_plan}
                fallback_shards = [s for s in reversed(range(total_shards)) if s not in used] + list(reversed([sh for sh, _, _ in ai_plan]))
                for sh_idx in fallback_shards:
                    need = target_n - len(gen_ai)
                    if need <= 0:
                        break
                    got = stream_shard_samples(
                        hf_gen=hf_gen,
                        canon_gen=canon_gen,
                        shard_idx=sh_idx,
                        total_shards=total_shards,
                        target_label=1,
                        quota=(need if sh_idx not in used else target_n),
                        stride=1,
                        out_dir=out_dir,
                        existing_records=existing,
                    )
                    for rec in got:
                        if rec["relpath"] not in seen_rel and len(gen_ai) < target_n:
                            seen_rel.add(rec["relpath"])
                            gen_ai.append(rec)

        all_records.extend(gen_real[:target_n])
        all_records.extend(gen_ai[:target_n])
        save_manifest_and_summary(all_records, out_dir)
        print(f"  >>> Xong {canon_gen}: {len(gen_real)} real + {len(gen_ai)} ai | Tong tich luy={len(all_records)} anh", flush=True)

    dt = time.perf_counter() - t_start
    print(f"\n[HOAN TAT GENIMAGE PREP] Tong {len(all_records)} anh | Thoi gian: {dt/60.0:.2f} phut | Manifest: {out_dir / 'manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
