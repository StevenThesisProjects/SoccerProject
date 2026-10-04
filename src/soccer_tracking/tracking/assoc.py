"""Ghép cặp track–detection: IoU, Hungarian (scipy linear_sum_assignment), cost tổng hợp."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

INF_COST = 1e6


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa (N,4) và (M,4) bbox xyxy."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def linear_assignment(cost: np.ndarray, thresh: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian trên ma trận cost (N_track, N_det); chỉ nhận cặp có cost <= thresh.

    Trả về (matches (K,2) [track_idx, det_idx], unmatched_tracks, unmatched_dets).
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty((0, 2), int), np.arange(n), np.arange(m)
    c = np.where(np.isfinite(cost), cost, INF_COST)
    r, k = linear_sum_assignment(c)
    ok = c[r, k] <= thresh
    matches = np.stack([r[ok], k[ok]], axis=1) if ok.any() else np.empty((0, 2), int)
    um_t = np.setdiff1d(np.arange(n), matches[:, 0])
    um_d = np.setdiff1d(np.arange(m), matches[:, 1])
    return matches, um_t, um_d


def angle_cost(track_dirs: np.ndarray, track_last: np.ndarray, det_pos: np.ndarray,
               valid: np.ndarray) -> np.ndarray:
    """OCM (OC-SORT): |góc| giữa hướng chuyển động QUAN SÁT của track và hướng last_obs -> detection, chuẩn hoá [0,1].

    track_dirs: (N,2) vector đơn vị; track_last: (N,2) vị trí quan sát cuối; det_pos: (M,2); valid: (N,) bool.
    """
    if len(track_dirs) == 0 or len(det_pos) == 0:
        return np.zeros((len(track_dirs), len(det_pos)))
    d = det_pos[None, :, :] - track_last[:, None, :]
    norm = np.linalg.norm(d, axis=2, keepdims=True)
    d = d / np.maximum(norm, 1e-6)
    cos = np.clip((d * track_dirs[:, None, :]).sum(axis=2), -1, 1)
    ang = np.arccos(cos) / np.pi
    ang[~valid] = 0.0
    ang[(norm[..., 0] < 1e-3)] = 0.0
    return ang
