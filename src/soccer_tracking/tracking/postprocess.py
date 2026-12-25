"""Hậu xử lý tracks.csv (offline, sau tracker + nối ReID): nội suy khe ngắn + làm mượt toạ độ sân.

Tracker chỉ xuất dòng ở frame có detection khớp. Detector sót vài frame (che khuất, mờ do chuyển động) thì track có
khe: TrackEval tính FN ở các frame đó, heatmap thiếu điểm. Bước này:

1. Bỏ track quá ngắn (`min_len` frame) - thường là detection nhiễu, làm FP và tạo ID lẻ.
2. Nội suy tuyến tính bbox + (X_m, Y_m) trong khe ≤ `max_gap` frame của cùng một track_id, nếu đi kịp
   (khoảng cách sân ≤ `v_max`·Δt + `margin`). Dòng nội suy có `is_interp = 1`, `is_predicted = 0`, conf = `interp_conf`.
3. Làm mượt (X_m, Y_m) trên từng đoạn liên tục bằng Savitzky-Golay cửa sổ `smooth_window` (0 = tắt):
   bớt rung do H và do bbox nhảy, không đổi bbox ảnh.

Chọn tham số trên `valid` (scripts/quick_valid.py), chỉ báo cáo bộ đã chọn trên `test`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analytics import signal as sg

DEFAULTS = dict(min_len=0, max_gap=0, v_max=10.0, margin=3.0, interp_conf=0.3, smooth_window=0, smooth_poly=2,
                fps=25.0)
BOX = ["x1", "y1", "x2", "y2"]


def _interp_one(g: pd.DataFrame, p: dict) -> pd.DataFrame:
    fr = g.frame_id.to_numpy(int)
    gaps = np.diff(fr)
    new = []
    for k in np.where((gaps > 1) & (gaps <= p["max_gap"] + 1))[0]:
        a, b = g.iloc[k], g.iloc[k + 1]
        n = int(gaps[k])
        pa, pb = np.array([a.X_m, a.Y_m], float), np.array([b.X_m, b.Y_m], float)
        if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
            if np.linalg.norm(pb - pa) > p["v_max"] * n / p["fps"] + p["margin"]:
                continue
        w = np.arange(1, n)[:, None] / n
        rows = pd.DataFrame((1 - w) * a[BOX + ["X_m", "Y_m", "u", "v"]].to_numpy(float)
                            + w * b[BOX + ["X_m", "Y_m", "u", "v"]].to_numpy(float),
                            columns=BOX + ["X_m", "Y_m", "u", "v"])
        rows["frame_id"] = fr[k] + np.arange(1, n)
        rows["track_id"] = a.track_id
        rows["conf"] = p["interp_conf"]
        rows["class_id"] = a.class_id
        rows["team_id"] = a.team_id
        rows["is_predicted"] = 0
        rows["is_interp"] = 1
        new.append(rows)
    return pd.concat([g] + new, ignore_index=True) if new else g


def _smooth_one(g: pd.DataFrame, p: dict) -> pd.DataFrame:
    fr = g.frame_id.to_numpy(int)
    xy = g[["X_m", "Y_m"]].to_numpy(float)
    ok = np.all(np.isfinite(xy), axis=1)
    seg = np.cumsum(np.r_[True, (np.diff(fr) != 1) | (ok[1:] != ok[:-1])])
    out = xy.copy()
    for s in np.unique(seg[ok]):
        m = (seg == s) & ok
        for c in (0, 1):
            out[m, c] = sg.savgol(xy[m, c], p["smooth_window"], p["smooth_poly"])
    g = g.copy()
    g[["X_m", "Y_m"]] = out
    return g


def postprocess_tracks(tracks: pd.DataFrame, **params) -> tuple[pd.DataFrame, dict]:
    """tracks.csv -> tracks.csv đã hậu xử lý (+ cột is_interp) và thống kê."""
    p = {**DEFAULTS, **params}
    df = tracks.copy()
    if "is_interp" not in df:
        df["is_interp"] = 0
    n0, ids0 = len(df), df.track_id.nunique()
    if p["min_len"] > 1:
        L = df.groupby("track_id").frame_id.transform("size")
        df = df[L >= p["min_len"]]
    parts = []
    for _, g in df.sort_values(["track_id", "frame_id"]).groupby("track_id", sort=False):
        g = g.drop_duplicates("frame_id").reset_index(drop=True)
        if p["max_gap"] > 0 and len(g) > 1:
            g = _interp_one(g, p).sort_values("frame_id").reset_index(drop=True)
        if p["smooth_window"] >= 3 and len(g) >= 3:
            g = _smooth_one(g, p)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]
    out = out[tracks.columns.tolist() + ["is_interp"] if "is_interp" not in tracks else tracks.columns.tolist()]
    for c in ("frame_id", "track_id", "class_id", "team_id", "is_predicted", "is_interp"):
        out[c] = out[c].astype(int)
    out = out.sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
    stats = {"rows_before": n0, "rows_after": len(out), "n_interp": int(out.is_interp.sum()),
             "ids_before": int(ids0), "ids_after": int(out.track_id.nunique())}
    return out, stats
