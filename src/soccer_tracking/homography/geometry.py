"""Homography cơ bản: DLT + chuẩn hoá Hartley, RANSAC, kiểm tra suy biến, đổi toạ độ (Task 2.1, 2.3, 2.5).

Quy ước: H luôn là ma trận 3x3 ánh xạ PIXEL ẢNH -> MÉT TRÊN SÂN (image -> pitch).
"""

from __future__ import annotations

import cv2
import numpy as np


# ───────────────────────── biến đổi điểm ─────────────────────────
def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Áp homography lên (N, 2) điểm. Điểm có w <= 0 (sau chân trời) hoặc H NaN -> NaN."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    out = np.full_like(pts, np.nan)
    if H is None or not np.all(np.isfinite(H)) or len(pts) == 0:
        return out
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, float).T
    ok = p[:, 2] > 1e-12
    out[ok] = p[ok, :2] / p[ok, 2:3]
    return out


def pixel2meter(uv, H_img2m: np.ndarray) -> np.ndarray:
    """(u, v) pixel -> (X, Y) mét trên sân."""
    return apply_h(H_img2m, uv)


def meter2pixel(xy, H_img2m: np.ndarray) -> np.ndarray:
    """(X, Y) mét -> (u, v) pixel."""
    if H_img2m is None or not np.all(np.isfinite(H_img2m)):
        return np.full((len(np.asarray(xy).reshape(-1, 2)), 2), np.nan)
    return apply_h(np.linalg.inv(H_img2m), xy)


def normalize_h(H: np.ndarray) -> np.ndarray:
    """Chuẩn hoá H (image -> pitch): |H[2,2]| = 1 và DẤU chuẩn H[2,1] > 0.

    Toạ độ thuần nhất xác định sai khác một hệ số, nhưng ta dùng dấu của w để loại điểm phía trên
    đường chân trời (w <= 0). Camera nhìn chúc xuống => đi xuống trong ảnh thì w tăng => h32 > 0.
    Chỉ chia cho H[2,2] (âm khi góc trên-trái ảnh nằm trên chân trời) sẽ lật dấu toàn bộ.
    """
    H = np.asarray(H, float)
    H = H / abs(H[2, 2]) if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)
    if H[2, 1] < 0:
        H = -H
    return H


# ───────────────────────── DLT ─────────────────────────
def hartley_normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hoá Hartley: dời trọng tâm về gốc, scale để khoảng cách TB tới gốc = sqrt(2).

    Trả về (T, pts_n) với pts_n = T · pts (toạ độ thuần nhất).
    """
    pts = np.asarray(pts, float).reshape(-1, 2)
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 1e-12 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return T, apply_h(T, pts)


def dlt_homography(src, dst, normalize: bool = True) -> np.ndarray:
    """Direct Linear Transform (cài tay, phục vụ báo cáo / đối chiếu với cv2).

    Mỗi cặp (x, y) -> (x', y') cho 2 phương trình của A·h = 0:
        [-x, -y, -1,  0,  0,  0, x'x, x'y, x']
        [ 0,  0,  0, -x, -y, -1, y'x, y'y, y']
    h = vector kỳ dị phải ứng với trị kỳ dị nhỏ nhất của A (SVD). Cần >= 4 cặp, không 3 điểm nào thẳng hàng.
    """
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Cần >= 4 cặp điểm tương ứng")
    if normalize:
        Ts, src_n = hartley_normalize(src)
        Td, dst_n = hartley_normalize(dst)
    else:
        Ts = Td = np.eye(3)
        src_n, dst_n = src, dst
    rows = []
    for (x, y), (xp, yp) in zip(src_n, dst_n, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp])
        rows.append([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Hn = Vt[-1].reshape(3, 3)
    return normalize_h(np.linalg.inv(Td) @ Hn @ Ts)


# ───────────────────────── kiểm tra suy biến ─────────────────────────
def degeneracy_report(img_pts, pitch_pts) -> dict:
    """Cảnh báo cấu hình điểm dễ làm H suy biến (ít điểm, thẳng hàng, dồn cụm)."""
    pitch_pts = np.asarray(pitch_pts, float).reshape(-1, 2)
    img_pts = np.asarray(img_pts, float).reshape(-1, 2)
    rep = {"n_points": int(len(pitch_pts)), "warnings": []}
    if len(pitch_pts) < 4:
        rep["warnings"].append("Cần ít nhất 4 điểm")
        return rep

    def spread(p):
        sv = np.linalg.svd(p - p.mean(0), compute_uv=False)
        return float(sv[1] / sv[0]) if sv[0] > 0 else 0.0

    rep["spread_pitch"] = spread(pitch_pts)
    rep["spread_image"] = spread(img_pts)
    if rep["spread_pitch"] < 0.1:
        rep["warnings"].append("Các điểm gần thẳng hàng trên sân -> H suy biến; thêm điểm ngoài đường đó")
    # có bộ 4 điểm nào không có 3 điểm thẳng hàng không?
    if len(pitch_pts) == 4:
        for i in range(4):
            q = np.delete(pitch_pts, i, axis=0)
            a, b = q[1] - q[0], q[2] - q[0]
            area = 0.5 * abs(a[0] * b[1] - a[1] * b[0])
            if area < 1.0:  # m^2
                rep["warnings"].append("Có 3 trong 4 điểm thẳng hàng -> H không xác định")
                break
    ext = np.ptp(pitch_pts, axis=0)
    rep["extent_m"] = [float(ext[0]), float(ext[1])]
    if min(ext) < 5:
        rep["warnings"].append(f"Điểm dồn cụm (trải {ext[0]:.1f} x {ext[1]:.1f} m) -> sai số lớn ở xa")
    return rep


# ───────────────────────── ước lượng H ─────────────────────────
def estimate_homography(img_pts, pitch_pts, ransac_thresh_m: float = 1.0,
                        method: str = "ransac") -> tuple[np.ndarray, np.ndarray]:
    """H (image -> pitch) từ các cặp điểm. Trả về (H, inlier_mask bool).

    method: 'ransac' (cv2.RANSAC, ngưỡng tính bằng MÉT trên sân), 'lmeds', 'dlt' (cài tay, không loại outlier).
    Với 4 điểm, RANSAC = nghiệm chính xác; RANSAC chỉ có ý nghĩa khi >= 5-6 điểm.
    """
    src = np.asarray(img_pts, np.float64).reshape(-1, 2)
    dst = np.asarray(pitch_pts, np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise ValueError("Cần >= 4 điểm")
    if method == "dlt":
        return dlt_homography(src, dst), np.ones(len(src), bool)
    flag = {"ransac": cv2.RANSAC, "lmeds": cv2.LMEDS}[method]
    H, mask = cv2.findHomography(src, dst, flag, ransac_thresh_m, maxIters=5000, confidence=0.999)
    if H is None:
        raise RuntimeError("cv2.findHomography thất bại (điểm suy biến?)")
    inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(src), bool)
    # tinh chỉnh lại trên inlier bằng least squares (method=0)
    if inl.sum() >= 4:
        H2, _ = cv2.findHomography(src[inl], dst[inl], 0)
        if H2 is not None:
            H = H2
    return normalize_h(H), inl


def reprojection_errors(H_img2m, img_pts, pitch_pts) -> tuple[np.ndarray, np.ndarray]:
    """(err_m, err_px): sai số trên sân (mét, chiếu xuôi) và trên ảnh (pixel, chiếu ngược)."""
    img_pts = np.asarray(img_pts, float).reshape(-1, 2)
    pitch_pts = np.asarray(pitch_pts, float).reshape(-1, 2)
    err_m = np.linalg.norm(pixel2meter(img_pts, H_img2m) - pitch_pts, axis=1)
    err_px = np.linalg.norm(meter2pixel(pitch_pts, H_img2m) - img_pts, axis=1)
    return err_m, err_px


def is_plausible(H_img2m: np.ndarray, frame_size: tuple[int, int], pitch_len: float = 105.0,
                 pitch_wid: float = 68.0) -> bool:
    """Kiểm tra nhanh H có hợp lý: hữu hạn, nửa dưới ảnh chiếu vào vùng gần sân, giữ hướng."""
    if H_img2m is None or not np.all(np.isfinite(H_img2m)):
        return False
    w, h = frame_size
    probe = np.array([[w * 0.5, h * 0.95], [w * 0.1, h * 0.7], [w * 0.9, h * 0.7]])
    xy = pixel2meter(probe, H_img2m)
    if not np.all(np.isfinite(xy)):
        return False
    m = 40.0
    if np.any(xy[:, 0] < -m) or np.any(xy[:, 0] > pitch_len + m) or np.any(xy[:, 1] < -m) \
            or np.any(xy[:, 1] > pitch_wid + m):
        return False
    return True
