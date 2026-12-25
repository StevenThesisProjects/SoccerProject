"""Đặc trưng màu áo của một detection (Task 4.1, 4.2).

Quy trình cho mỗi bbox:
    1. Cắt vùng thân trên: theo chiều cao từ `top` đến `bottom` của bbox (mặc định 12 %-45 % ≈ 1/3 trên, bỏ đầu),
       theo chiều ngang bỏ `side` mỗi bên (bỏ tay/nền).
    2. Loại pixel cỏ bằng mask màu xanh trong HSV (OpenCV: H 0-179).
    3. Tính các mô tả màu trên pixel còn lại (không phụ thuộc cách chọn thuật toán phân cụm):
         hsv_hist   16 (H) x 3 (S) = 48 chiều, chuẩn hoá tổng = 1
         hsv_mean   trung vị của (S.cosH, S.sinH, V) - H là góc nên đưa về toạ độ cực
         lab_mean   trung vị CIELAB (L, a, b)
         lab_hist   histogram 4 (L) x 5 (a) x 5 (b) = 100 chiều
         meta       số pixel dùng được, tỉ lệ cỏ trong vùng cắt
    Mọi mô tả gộp trong một vector `STATS_DIM` chiều; dùng `select(F, name)` để lấy phần cần.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

N_H, N_S = 16, 3
LAB_BINS = (4, 5, 5)
_SLICES = {}
_pos = 0
for _name, _dim in (("hsv_hist", N_H * N_S), ("hsv_mean", 3), ("lab_mean", 3),
                    ("lab_hist", LAB_BINS[0] * LAB_BINS[1] * LAB_BINS[2]), ("meta", 2)):
    _SLICES[_name] = slice(_pos, _pos + _dim)
    _pos += _dim
STATS_DIM = _pos
FEATURES = tuple(n for n in _SLICES if n != "meta")


@dataclass(frozen=True)
class Region:
    """Vùng cắt tương đối theo bbox."""

    top: float = 0.12
    bottom: float = 0.45
    side: float = 0.20


TORSO = Region(0.12, 0.45, 0.20)        # 1/3 trên, bỏ đầu (mặc định)
THIRD = Region(0.00, 0.33, 0.15)        # đúng 1/3 trên bbox, gồm cả đầu
TORSO_WIDE = Region(0.15, 0.50, 0.10)   # thân dài hơn, nhiều tay hơn (giống appearance.py)
REGIONS = {"torso": TORSO, "third": THIRD, "torso_wide": TORSO_WIDE}

# Mask cỏ (HSV OpenCV): xanh lá rộng. Có thể chỉnh theo sân.
GRASS_H = (28, 95)
GRASS_S_MIN = 35
GRASS_V_MIN = 35


def select(F: np.ndarray, name: str) -> np.ndarray:
    return F[..., _SLICES[name]]


def torso_box(bbox, shape, region: Region = TORSO) -> tuple[int, int, int, int]:
    h_img, w_img = shape[:2]
    x1, y1, x2, y2 = bbox
    bh, bw = y2 - y1, x2 - x1
    xa, xb = int(max(0, round(x1 + region.side * bw))), int(min(w_img, round(x2 - region.side * bw)))
    ya, yb = int(max(0, round(y1 + region.top * bh))), int(min(h_img, round(y1 + region.bottom * bh)))
    return xa, ya, xb, yb


def grass_mask(hsv: np.ndarray) -> np.ndarray:
    """hsv: (..., 3) uint8 -> mask bool, True = cỏ."""
    return ((hsv[..., 0] >= GRASS_H[0]) & (hsv[..., 0] <= GRASS_H[1])
            & (hsv[..., 1] >= GRASS_S_MIN) & (hsv[..., 2] >= GRASS_V_MIN))


def _empty() -> np.ndarray:
    v = np.zeros(STATS_DIM, np.float32)
    v[_SLICES["hsv_hist"]] = 1.0 / (N_H * N_S)
    v[_SLICES["lab_hist"]] = 1.0 / (LAB_BINS[0] * LAB_BINS[1] * LAB_BINS[2])
    return v


def region_stats(patch_bgr: np.ndarray) -> np.ndarray:
    """Mô tả màu của một patch (đã cắt vùng thân) -> vector STATS_DIM."""
    out = _empty()
    if patch_bgr.size == 0 or patch_bgr.shape[0] < 2 or patch_bgr.shape[1] < 2:
        return out
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    g = grass_mask(hsv)
    total = hsv.shape[0] * hsv.shape[1]
    out[_SLICES["meta"]] = (0.0, g.sum() / total)
    keep = ~g.reshape(-1)
    n = int(keep.sum())
    out[_SLICES["meta"]][0] = n
    if n < 5:
        return out
    px = hsv.reshape(-1, 3)[keep].astype(np.float32)
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep].astype(np.float32)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0

    hb = np.minimum((px[:, 0] * N_H / 180.0).astype(np.int32), N_H - 1)
    sb = np.minimum((px[:, 1] * N_S / 256.0).astype(np.int32), N_S - 1)
    h = np.bincount(hb * N_S + sb, minlength=N_H * N_S).astype(np.float32)
    out[_SLICES["hsv_hist"]] = h / h.sum()

    ang = px[:, 0] * (2 * np.pi / 180.0)
    sat = px[:, 1] / 255.0
    out[_SLICES["hsv_mean"]] = (np.median(sat * np.cos(ang)), np.median(sat * np.sin(ang)), np.median(px[:, 2]) / 255.0)
    out[_SLICES["lab_mean"]] = np.median(lab, axis=0)

    lb = np.clip((lab[:, 0] / 100.0 * LAB_BINS[0]).astype(np.int32), 0, LAB_BINS[0] - 1)
    ab = np.clip(((lab[:, 1] + 50.0) / 100.0 * LAB_BINS[1]).astype(np.int32), 0, LAB_BINS[1] - 1)
    bb = np.clip(((lab[:, 2] + 50.0) / 100.0 * LAB_BINS[2]).astype(np.int32), 0, LAB_BINS[2] - 1)
    hl = np.bincount((lb * LAB_BINS[1] + ab) * LAB_BINS[2] + bb, minlength=int(np.prod(LAB_BINS))).astype(np.float32)
    out[_SLICES["lab_hist"]] = hl / hl.sum()
    return out


def crop_stats(frame: np.ndarray, bbox, region: Region = TORSO) -> np.ndarray:
    """Vector đặc trưng của một bbox trên frame đầy đủ."""
    xa, ya, xb, yb = torso_box(bbox, frame.shape, region)
    if xb - xa < 2 or yb - ya < 2:
        return _empty()
    return region_stats(frame[ya:yb, xa:xb])


def frame_stats(frame: np.ndarray, bboxes, region: Region = TORSO) -> np.ndarray:
    """Nhiều bbox trên cùng một frame -> (n, STATS_DIM)."""
    if len(bboxes) == 0:
        return np.zeros((0, STATS_DIM), np.float32)
    return np.stack([crop_stats(frame, b, region) for b in bboxes]).astype(np.float32)
