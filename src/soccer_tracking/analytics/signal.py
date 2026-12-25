"""Xử lý chuỗi thời gian cho quỹ đạo: Savitzky-Golay (numpy thuần), nội suy khe hở, tách đoạn liên tục.

Không phụ thuộc scipy để chạy được ở mọi máy; kết quả khớp `scipy.signal.savgol_filter(..., mode="interp")`
(tests/test_analytics.py so sánh khi có scipy).
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial

import numpy as np


@lru_cache(maxsize=64)
def _coeffs(window: int, poly: int, deriv: int) -> np.ndarray:
    m = window // 2
    x = np.arange(-m, m + 1, dtype=float)
    A = np.vander(x, poly + 1, increasing=True)             # (w, poly+1)
    return np.linalg.pinv(A)[deriv] * factorial(deriv)       # hệ số cho đạo hàm bậc `deriv` tại tâm cửa sổ


def fit_window(n: int, window: int, poly: int) -> int:
    """Cửa sổ lẻ lớn nhất ≤ min(window, n); 0 nếu quá ngắn để khớp đa thức bậc `poly`."""
    w = min(window, n)
    if w % 2 == 0:
        w -= 1
    return w if w >= poly + 2 else 0


def savgol(y: np.ndarray, window: int, poly: int = 2, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Savitzky-Golay cho chuỗi 1-D (không NaN). `delta` = bước thời gian (s) khi deriv > 0.

    Phần giữa dùng tích chập; hai đầu khớp đa thức trên cửa sổ đầu/cuối (giống scipy mode='interp')."""
    y = np.asarray(y, float)
    w = fit_window(len(y), window, poly)
    if w == 0:
        return y.copy() if deriv == 0 else np.zeros_like(y)
    m = w // 2
    c = _coeffs(w, poly, deriv) / (delta ** deriv)
    out = np.empty_like(y)
    out[m:len(y) - m] = np.correlate(y, c, mode="valid")   # out[i] = Σ_j c[j]·y[i-m+j]
    x = np.arange(w, dtype=float)
    for sl, xs in ((slice(0, w), x[:m]), (slice(len(y) - w, len(y)), x[w - m:])):
        p = np.polyfit(x, y[sl], poly)
        if deriv:
            p = np.polyder(p, deriv)
        val = np.polyval(p, xs) / (delta ** deriv)
        if sl.start == 0:
            out[:m] = val
        else:
            out[len(y) - m:] = val
    return out


def segments(frames: np.ndarray, valid: np.ndarray | None = None, max_gap: int = 0) -> list[slice]:
    """Tách chuỗi theo frame thành các đoạn liên tục (khe hở frame > max_gap+1 hoặc điểm không hợp lệ là điểm cắt).

    `frames`: tăng dần. Trả về list slice trên mảng đầu vào; đoạn có thể chứa khe ≤ max_gap
    (đã được nội suy trước đó)."""
    n = len(frames)
    if n == 0:
        return []
    cut = np.flatnonzero(np.diff(frames) > max_gap + 1) + 1
    bounds = [0, *cut.tolist(), n]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if valid is None:
            out.append(slice(a, b))
        else:                                             # tách thêm ở chỗ không hợp lệ
            v = valid[a:b]
            idx = np.flatnonzero(v)
            if len(idx):
                start = prev = idx[0]
                for i in idx[1:]:
                    if i != prev + 1:
                        out.append(slice(a + start, a + prev + 1))
                        start = i
                    prev = i
                out.append(slice(a + start, a + prev + 1))
    return out


def interp_gaps(frames: np.ndarray, vals: np.ndarray, max_gap: int):
    """Nội suy tuyến tính các khe ≤ max_gap frame. -> (frames_full, vals_full, is_interp, segment_id)

    Khe lớn hơn max_gap không được lấp: chuỗi được cắt thành các đoạn (segment_id tăng dần)."""
    frames = np.asarray(frames, int)
    vals = np.asarray(vals, float)
    if len(frames) == 0:
        return frames, vals, np.zeros(0, bool), np.zeros(0, int)
    ff, vv, ii, seg = [frames[0]], [vals[0]], [False], [0]
    s = 0
    for k in range(1, len(frames)):
        gap = frames[k] - frames[k - 1] - 1
        if gap > max_gap:
            s += 1
        elif gap > 0:
            t = np.arange(1, gap + 1) / (gap + 1)
            fill = frames[k - 1] + np.arange(1, gap + 1)
            ff.extend(fill.tolist())
            vv.extend((vals[k - 1] + (vals[k] - vals[k - 1]) * t[:, None] if vals.ndim == 2
                       else vals[k - 1] + (vals[k] - vals[k - 1]) * t).tolist())
            ii.extend([True] * gap)
            seg.extend([s] * gap)
        ff.append(frames[k])
        vv.append(vals[k])
        ii.append(False)
        seg.append(s)
    return np.array(ff, int), np.array(vv, float), np.array(ii, bool), np.array(seg, int)
