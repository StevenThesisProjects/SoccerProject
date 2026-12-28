"""Trạng thái 1 track dùng chung cho PitchTracker (cổ điển) và GNNTracker.

Mỗi track có:
  * pitch KF [X, Y, Vx, Vy] (mét) - motion prior chính, bất biến với pan/zoom camera
  * pixel KF kiểu SORT - dự phòng khi frame không có H, và để dự đoán kích thước bbox
  * lịch sử quan sát (frame, XY, bbox, conf, appearance) - cho OCM/OCR/ORU và cửa sổ GNN
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from ..types import TEAM_UNKNOWN, Detection, Track
from .kalman import measurement_cov, pitch_kf, sort_kf, sort_predict, xyxy_to_z


@dataclass
class Obs:
    frame: int
    xy: np.ndarray | None        # mét (None nếu frame không có H)
    bbox: np.ndarray             # xyxy pixel
    conf: float
    app: np.ndarray | None = None
    node: object = None          # dữ liệu node riêng cho GNN (tuỳ chọn)


class PitchTrack:
    def __init__(self, tid: int, det: Detection, frame: int, xy, R, dt: float, cfg: dict,
                 team: int = TEAM_UNKNOWN, app=None, history: int = 60):
        self.id = tid
        self.cfg = cfg
        self.dt = dt
        self.kf = None
        if xy is not None:
            self.kf = pitch_kf(xy, dt, cfg.get("sigma_a", 3.0), cfg.get("sigma_m", 0.5))
            if R is not None:
                self.kf.P[:2, :2] = R
        self.pix = sort_kf(det.bbox)
        self.obs: deque[Obs] = deque(maxlen=history)
        self.obs.append(Obs(frame, None if xy is None else np.asarray(xy, float), np.asarray(det.bbox, float),
                            det.conf, app))
        self.snapshot = self.kf.copy_state() if self.kf else None
        self.hits, self.hit_streak, self.tsu, self.age = 1, 1, 0, 0
        self.classes = Counter([det.class_id])
        self.teams = Counter([team]) if team != TEAM_UNKNOWN else Counter()
        self.app = None if app is None else np.asarray(app, float)
        self.pred_xy: np.ndarray | None = None if xy is None else np.asarray(xy, float)
        self.pred_bbox = np.asarray(det.bbox, float)
        self.last_det = det

    # ───── thuộc tính ─────
    @property
    def last(self) -> Obs:
        return self.obs[-1]

    @property
    def last_xy(self) -> np.ndarray | None:
        for o in reversed(self.obs):
            if o.xy is not None:
                return o.xy
        return None

    @property
    def last_xy_frame(self) -> int | None:
        for o in reversed(self.obs):
            if o.xy is not None:
                return o.frame
        return None

    @property
    def team(self) -> int:
        return self.teams.most_common(1)[0][0] if self.teams else TEAM_UNKNOWN

    @property
    def class_id(self) -> int:
        return self.classes.most_common(1)[0][0]

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.x[2:4].copy() if self.kf is not None else np.zeros(2)

    def observed_direction(self, delta: int = 3) -> tuple[np.ndarray, float] | None:
        """OCM: hướng (vector đơn vị) & tốc độ (m/s) giữa obs cuối và obs cách ~delta frame trước."""
        pts = [o for o in self.obs if o.xy is not None]
        if len(pts) < 2:
            return None
        last = pts[-1]
        prev = None
        for o in reversed(pts[:-1]):
            prev = o
            if last.frame - o.frame >= delta:
                break
        d = last.xy - prev.xy
        n = np.linalg.norm(d)
        gap = max(last.frame - prev.frame, 1)
        if n < 1e-6:
            return None
        return d / n, float(n / (gap * self.dt))

    # ───── chu trình KF ─────
    def predict(self, H_m2img: np.ndarray | None):
        pix_pred = sort_predict(self.pix)
        if self.kf is not None:
            self.kf.predict()
            self.pred_xy = self.kf.x[:2].copy()
        w = self.last.bbox[2] - self.last.bbox[0]
        h = self.last.bbox[3] - self.last.bbox[1]
        if self.kf is not None and H_m2img is not None:
            p = H_m2img @ np.r_[self.pred_xy, 1.0]
            if p[2] > 1e-9:
                u, v = p[0] / p[2], p[1] / p[2]
                self.pred_bbox = np.array([u - w / 2, v - h, u + w / 2, v])
            else:
                self.pred_bbox = pix_pred
        else:
            self.pred_bbox = pix_pred
        self.age += 1
        if self.tsu > 0:
            self.hit_streak = 0
        self.tsu += 1

    def update(self, det: Detection, frame: int, xy, R, team: int = TEAM_UNKNOWN, app=None, oru: bool = False,
               node=None):
        gap = self.tsu
        self.pix.update(xyxy_to_z(det.bbox))
        if xy is not None:
            xy = np.asarray(xy, float)
            if self.kf is None:
                self.kf = pitch_kf(xy, self.dt, self.cfg.get("sigma_a", 3.0), self.cfg.get("sigma_m", 0.5))
            elif oru and gap > 1 and self.snapshot is not None and self.last_xy is not None:
                self._oru(xy, R, gap)
            else:
                self.kf.update(xy, R)
            self.snapshot = self.kf.copy_state()
        self.obs.append(Obs(frame, xy, np.asarray(det.bbox, float), det.conf, app, node))
        self.hits += 1
        self.hit_streak += 1
        self.tsu = 0
        self.classes[det.class_id] += 1
        if team != TEAM_UNKNOWN:
            self.teams[team] += 1
        if app is not None:
            a = self.cfg.get("app_ema", 0.9)
            self.app = np.asarray(app, float) if self.app is None else a * self.app + (1 - a) * np.asarray(app)
        self.last_det = det

    def _oru(self, xy, R, gap: int):
        """ORU (OC-SORT): khôi phục KF ở thời điểm quan sát cuối, cập nhật lại bằng quỹ đạo ảo nội suy."""
        z0 = self.last_xy
        self.kf.set_state(self.snapshot)
        for k in range(1, gap + 1):
            self.kf.predict()
            z = z0 + (xy - z0) * k / gap
            self.kf.update(z, R)

    def to_track(self, frame: int, predicted: bool) -> Track:
        if predicted:
            bbox, conf = self.pred_bbox, 0.0
            xy = self.pred_xy
        else:
            bbox, conf = self.last.bbox, self.last.conf
            xy = self.kf.x[:2] if self.kf is not None else self.last.xy
        return Track(frame, self.id, tuple(float(v) for v in bbox), float(conf), int(self.class_id), int(self.team),
                     None if xy is None else (float(xy[0]), float(xy[1])), predicted)


def det_pitch_coords(dets, H_img2m, sigma_px: float = 3.0):
    """Foot point -> (XY (N,2) hoặc None, list R (2x2) hoặc None)."""
    if H_img2m is None or not np.all(np.isfinite(H_img2m)) or len(dets) == 0:
        return None, None
    uv = np.array([d.foot_point for d in dets], float)
    p = np.c_[uv, np.ones(len(uv))] @ H_img2m.T
    ok = p[:, 2] > 1e-9
    xy = np.full((len(dets), 2), np.nan)
    xy[ok] = p[ok, :2] / p[ok, 2:3]
    Rs = [measurement_cov(uv[i], H_img2m, sigma_px) if ok[i] else None for i in range(len(dets))]
    return xy, Rs
