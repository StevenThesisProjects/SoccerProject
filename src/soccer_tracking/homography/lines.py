"""Vạch trắng trên sân: trích mask, đo độ khớp template, tinh chỉnh H theo vạch.

- `LineMap.from_frame(frame)`: mask vạch trắng + distance transform.
- `line_residual(H, linemap)`: khoảng cách TB (pixel) từ vạch template (chiếu bằng H) tới vạch thật
  -> chỉ số chất lượng H KHÔNG cần nhãn, dùng phát hiện drift (Task 2.4) và kiểm tra (2.6).
- `refine_with_lines(H0, linemap)`: tinh chỉnh 8 tham số H để vạch template khớp vạch thật
  (dùng sau khi click tay để giảm sai số click, và để tự tái neo khi drift).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import normalize_h
from .pitch import PitchTemplate


@dataclass
class LineMap:
    mask: np.ndarray          # uint8 {0,255} vạch trắng
    field: np.ndarray         # uint8 {0,255} vùng sân (convex hull của cỏ)
    dist: np.ndarray          # float32 khoảng cách (pixel) tới vạch gần nhất
    scale: float = 1.0        # ảnh đã thu nhỏ theo hệ số này so với frame gốc

    @classmethod
    def from_frame(cls, frame: np.ndarray, scale: float = 0.5, exclude_boxes=None,
                   tophat_px: int = 15, tophat_thresh: int = 25, max_sat: int = 90,
                   min_blob_px: int = 30) -> LineMap:
        img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else frame
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # 1) vùng cỏ -> convex hull = vùng sân
        grass = ((h >= 30) & (h <= 90) & (s >= 40) & (v >= 40)).astype(np.uint8) * 255
        k = max(3, int(15 * scale) | 1)
        grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(grass)
        field = np.zeros_like(grass)
        if n > 1:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.fillPoly(field, [cv2.convexHull(np.vstack(cnts))], 255)

        # 2) vạch trắng = sáng hơn nền cục bộ (white top-hat) + ít bão hoà + trong sân
        kk = max(3, int(tophat_px * scale * 2) | 1)
        th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        mask = ((th > tophat_thresh) & (s < max_sat) & (field > 0)).astype(np.uint8) * 255
        if exclude_boxes is not None:
            for x1, y1, x2, y2 in np.asarray(exclude_boxes, float).reshape(-1, 4) * scale:
                cv2.rectangle(mask, (int(x1) - 2, int(y1) - 2), (int(x2) + 2, int(y2) + 2), 0, -1)
        # bỏ đốm nhỏ (nhiễu, logo, số áo)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(4, int(min_blob_px * scale))
        mask = (keep[lab] * 255).astype(np.uint8)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
        return cls(mask=mask, field=field, dist=dist, scale=scale)


def _project(H_m2img: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.c_[xy, np.ones(len(xy))] @ H_m2img.T
    ok = p[:, 2] > 1e-9
    uv = np.full((len(xy), 2), -1e6)
    uv[ok] = p[ok, :2] / p[ok, 2:3]
    return uv, ok


def _lookup(dist: np.ndarray, uv: np.ndarray, d_max: float) -> np.ndarray:
    m = cv2.remap(dist, uv[:, 0].astype(np.float32).reshape(1, -1), uv[:, 1].astype(np.float32).reshape(1, -1),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float(d_max))
    return np.minimum(m.ravel(), d_max)


def _visible(linemap: LineMap, uv: np.ndarray, ok: np.ndarray, erode_px: int = 3) -> np.ndarray:
    hgt, wid = linemap.field.shape
    inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < wid - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < hgt - 1)
    fld = cv2.erode(linemap.field, np.ones((erode_px, erode_px), np.uint8)) if erode_px > 1 else linemap.field
    vis = np.zeros(len(uv), bool)
    idx = np.where(inside)[0]
    vis[idx] = fld[uv[idx, 1].astype(int), uv[idx, 0].astype(int)] > 0
    return vis


def _scaled(H_img2m: np.ndarray, scale: float) -> np.ndarray:
    """H (frame gốc -> mét) -> H_m2img trên ảnh đã thu nhỏ."""
    S = np.diag([scale, scale, 1.0])
    return S @ np.linalg.inv(H_img2m)


def line_residual(H_img2m: np.ndarray, linemap: LineMap, pitch: PitchTemplate | None = None,
                  step: float = 0.5, d_max: float = 20.0) -> dict:
    """Độ khớp vạch: median / mean khoảng cách (pixel ảnh GỐC) + tỉ lệ điểm template nằm sát vạch."""
    pitch = pitch or PitchTemplate()
    if H_img2m is None or not np.all(np.isfinite(H_img2m)):
        return {"median_px": np.nan, "mean_px": np.nan, "inlier_ratio": np.nan, "n_visible": 0}
    xy = pitch.sample_points(step)
    uv, ok = _project(_scaled(H_img2m, linemap.scale), xy)
    vis = _visible(linemap, uv, ok)
    if vis.sum() < 20:
        return {"median_px": np.nan, "mean_px": np.nan, "inlier_ratio": np.nan, "n_visible": int(vis.sum())}
    d = _lookup(linemap.dist, uv[vis], d_max * linemap.scale) / linemap.scale
    return {"median_px": float(np.median(d)), "mean_px": float(d.mean()),
            "inlier_ratio": float((d < 3.0).mean()), "n_visible": int(vis.sum())}


def _solve(resid, p0: np.ndarray, f_scale: float, max_nfev: int) -> np.ndarray:
    """Huber least squares: scipy nếu có, không thì Levenberg–Marquardt numpy (homography/bundle.py)."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        from .bundle import levenberg_marquardt
        return levenberg_marquardt(resid, p0, huber_c=f_scale, max_iter=max(10, max_nfev // 8))[0]
    return least_squares(resid, p0, loss="huber", f_scale=f_scale, max_nfev=max_nfev, x_scale="jac",
                         diff_step=1e-4).x


def refine_with_lines(H_img2m: np.ndarray, linemap: LineMap, pitch: PitchTemplate | None = None,
                      step: float = 0.5, schedule=(30.0, 12.0, 6.0), max_nfev: int = 200) -> tuple[np.ndarray, dict]:
    """Tinh chỉnh H để vạch template khớp mask vạch trắng (least squares, loss Huber, coarse-to-fine).

    Tham số hoá: H_m2img = H0_m2img · N⁻¹ · (I + Δ) · N, N = chuẩn hoá toạ độ sân (tâm sân, chia 50 m)
    -> 8 tham số cùng bậc độ lớn, ổn định số học.
    """
    pitch = pitch or PitchTemplate()
    xy = pitch.sample_points(step)
    s = linemap.scale
    H0 = _scaled(H_img2m, s)
    uv0, ok0 = _project(H0, xy)
    vis = _visible(linemap, uv0, ok0)
    before = line_residual(H_img2m, linemap, pitch, step)
    if vis.sum() < 30:
        return H_img2m, {"ok": False, "reason": "quá ít vạch template trong khung hình", "before": before}
    pts = xy[vis]
    c = np.array([pitch.length / 2, pitch.width / 2])
    N = np.array([[1 / 50, 0, -c[0] / 50], [0, 1 / 50, -c[1] / 50], [0, 0, 1]])
    Ninv = np.linalg.inv(N)

    def H_of(p):
        D = np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6], p[7], 1.0]])
        return H0 @ Ninv @ D @ N

    p = np.zeros(8)
    for d_max in schedule:
        dm = d_max * s

        def resid(q, dm=dm):
            uv, ok = _project(H_of(q), pts)
            r = _lookup(linemap.dist, uv, dm)
            r[~ok] = dm
            return r

        p = _solve(resid, p, f_scale=max(1.0, 2.0 * s), max_nfev=max_nfev)
    H_new_m2img = np.diag([1 / s, 1 / s, 1.0]) @ H_of(p)
    H_new = normalize_h(np.linalg.inv(H_new_m2img))
    after = line_residual(H_new, linemap, pitch, step)
    improved = np.isfinite(after["median_px"]) and (
        not np.isfinite(before["median_px"]) or after["median_px"] <= before["median_px"])
    return (H_new if improved else H_img2m), {"ok": bool(improved), "before": before, "after": after}
