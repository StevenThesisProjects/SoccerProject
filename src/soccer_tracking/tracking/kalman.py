"""Kalman Filter (Task 3.3, 3.4) - cài bằng numpy, không phụ thuộc filterpy.

  predict:  x = F x            P = F P Fᵀ + Q
  update:   y = z - H x        S = H P Hᵀ + R      K = P Hᵀ S⁻¹
            x = x + K y        P = (I - K H) P
"""

from __future__ import annotations

import numpy as np


class KalmanFilter:
    def __init__(self, F, Hm, Q, R, x0, P0):
        self.F, self.H, self.Q, self.R = (np.asarray(a, float) for a in (F, Hm, Q, R))
        self.x = np.asarray(x0, float).reshape(-1)
        self.P = np.asarray(P0, float)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def innovation(self, z, R=None):
        R = self.R if R is None else R
        y = np.asarray(z, float) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        return y, S

    def update(self, z, R=None) -> np.ndarray:
        y, S = self.innovation(z, R)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(len(self.x)) - K @ self.H
        R = self.R if R is None else R
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # dạng Joseph, ổn định số học
        return self.x

    def mahalanobis(self, z, R=None) -> float:
        y, S = self.innovation(z, R)
        return float(y @ np.linalg.solve(S, y))

    def copy_state(self):
        return self.x.copy(), self.P.copy()

    def set_state(self, state):
        self.x, self.P = state[0].copy(), state[1].copy()


# ───────────────────────── SORT: state [u, v, s, r, u', v', s'] ─────────────────────────
def xyxy_to_z(b) -> np.ndarray:
    """bbox -> [u, v, s, r]: tâm, diện tích, tỉ lệ w/h."""
    x1, y1, x2, y2 = b
    w, h = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
    return np.array([x1 + w / 2, y1 + h / 2, w * h, w / h])


def x_to_xyxy(x) -> np.ndarray:
    s, r = max(x[2], 1e-3), max(x[3], 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


def sort_kf(bbox, q_scale: float = 1.0, r_scale: float = 1.0) -> KalmanFilter:
    """KF hằng vận tốc trên ảnh như SORT (Bewley 2016)."""
    F = np.eye(7)
    F[0, 4] = F[1, 5] = F[2, 6] = 1.0
    Hm = np.zeros((4, 7))
    Hm[:4, :4] = np.eye(4)
    R = np.diag([1.0, 1.0, 10.0, 10.0]) * r_scale
    P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])
    Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 1e-4]) * q_scale
    kf = KalmanFilter(F, Hm, Q, R, np.r_[xyxy_to_z(bbox), 0, 0, 0], P)
    return kf


def sort_predict(kf: KalmanFilter) -> np.ndarray:
    if kf.x[2] + kf.x[6] <= 0:      # diện tích âm -> tắt tốc độ đổi kích thước
        kf.x[6] = 0.0
    kf.predict()
    return x_to_xyxy(kf.x)


# ───────────────────────── Pitch-plane: state [X, Y, Vx, Vy] (mét) ─────────────────────────
def pitch_kf(xy, dt: float, sigma_a: float = 3.0, sigma_m: float = 0.5, v0_std: float = 3.0) -> KalmanFilter:
    """KF hằng vận tốc trên mặt sân.

    Q: nhiễu gia tốc trắng (sigma_a m/s²), Q = G Gᵀ σ_a², G = [dt²/2, dt]ᵀ cho mỗi trục.
    R: nhiễu đo vị trí (sigma_m m) - có thể thay R theo frame bằng `measurement_cov` (phụ thuộc H).
    """
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    q = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * sigma_a**2
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q
    Q[np.ix_([1, 3], [1, 3])] = q
    R = np.eye(2) * sigma_m**2
    P = np.diag([sigma_m**2, sigma_m**2, v0_std**2, v0_std**2])
    return KalmanFilter(F, Hm, Q, R, np.r_[xy, 0.0, 0.0], P)


def measurement_cov(uv, H_img2m: np.ndarray, sigma_px: float = 3.0, floor_m: float = 0.15) -> np.ndarray:
    """R (2x2, mét²) của foot point: Σ_m = J Σ_px Jᵀ, J = ∂(X,Y)/∂(u,v) tại foot point.

    Cầu thủ ở xa camera: 1 px ứng với nhiều mét hơn -> R lớn hơn -> KF tin quan sát ít hơn.
    """
    u, v = float(uv[0]), float(uv[1])
    p = H_img2m @ np.array([u, v, 1.0])
    w = p[2]
    X, Y = p[0] / w, p[1] / w
    J = np.array([[(H_img2m[0, 0] - X * H_img2m[2, 0]) / w, (H_img2m[0, 1] - X * H_img2m[2, 1]) / w],
                  [(H_img2m[1, 0] - Y * H_img2m[2, 0]) / w, (H_img2m[1, 1] - Y * H_img2m[2, 1]) / w]])
    R = J @ J.T * sigma_px**2
    return R + np.eye(2) * floor_m**2
