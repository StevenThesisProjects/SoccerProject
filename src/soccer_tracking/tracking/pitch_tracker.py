"""Sports-aware tracker cổ điển trên mặt sân (Task 3.4, 3.5, 3.6).

    C(i, j) = [w_dist·min(D_BEV/d_norm, 1) + w_IoU·(1 − IoU)] / (w_dist + w_IoU)
              + w_team·Cost_team + w_app·Cost_app + w_reid·Cost_reid + w_ocm·Cost_OCM
    D_BEV   = ‖ XY_KF_pred(track i) − XY(det j) ‖  (mét)
    Gating  : ‖ XY_last_obs − XY(det) ‖ ≤ v_max·Δt + margin  (v_max = 10 m/s)  -> ngoài cổng = ∞
    Cost_team = 1 nếu đội của track ≠ đội của detection (cả hai đã biết), ngược lại 0.
    Cost_reid = 1 − cosine(đặc trưng ReID trung bình trượt của track, ReID của detection).

Thứ tự ghép mỗi frame:
  1. Tầng 1  – detection conf ≥ high_thresh  vs mọi track (đang bám + tạm mất ≤ max_age)
  2. Tầng 2  – detection low ≤ conf < high    vs track còn thừa vừa bám ở frame trước (kiểu ByteTrack)
  3. OCR     – detection conf cao còn thừa     vs track còn thừa, dùng QUAN SÁT CUỐI (OC-SORT)
  4. Sinh track mới từ detection conf ≥ new_track_thresh còn thừa; xoá track mất > max_age.

Mỗi thành phần có cờ bật/tắt (use_bev, use_iou, use_team, use_ocm, use_ocr, use_oru, two_stage)
để chạy ablation A–D (Task 7.4). Frame không có H -> tự lùi về IoU trên pixel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..types import TEAM_UNKNOWN, Detection
from .assoc import iou_matrix, linear_assignment
from .base import BaseTracker, valid_H
from .oc import ocm_cost, ocr_associate
from .track_state import PitchTrack, det_pitch_coords

DEFAULTS = dict(
    high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
    match_thresh=0.75, match_thresh_low=0.6, max_age=30, min_hits=3,
    v_max=10.0, gate_margin=1.5, d_norm=3.0,
    w_dist=1.0, w_iou=1.0, w_team=1.0, w_app=0.0, w_ocm=0.2,
    use_bev=True, use_iou=True, use_team=True, use_app=False, use_ocm=True, use_ocr=True, use_oru=True,
    two_stage=True, sigma_a=3.0, sigma_m=0.5, sigma_px=3.0,
    ocm_delta=3, ocm_min_speed=1.0, ocr_thresh=0.8, output_predicted=False,
    use_reid=False, w_reid=0.0, hist_dim=48,      # appearance = [histogram áo (hist_dim) | ReID] khi use_reid
)


def hist_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 − histogram intersection giữa (N,D) và (M,D) (đã chuẩn hoá tổng = 1)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return 1.0 - np.minimum(a[:, None, :], b[None, :, :]).sum(axis=2)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 − cosine giữa (N,D) và (M,D); hàng toàn 0 (không có đặc trưng) -> cost 0 (không phạt)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    C = 1.0 - (a @ b.T) / np.maximum(na[:, None] * nb[None, :], 1e-9)
    C[(na[:, None] < 1e-6) | (nb[None, :] < 1e-6)] = 0.0
    return C


class PitchTracker(BaseTracker):
    name = "pitch"

    def __init__(self, fps: float = 25.0, **params):
        cfg = {**DEFAULTS, **{k: v for k, v in params.items() if v is not None}}
        super().__init__(fps, **cfg)
        self.cfg = cfg
        self.dt = 1.0 / fps
        self.reset()

    def reset(self):
        self.tracks: list[PitchTrack] = []
        self._next_id = 1
        self.frame_count = 0

    # ───────────────────────── cost ─────────────────────────
    def cost_matrix(self, T: list[PitchTrack], dets: list[Detection], det_xy, teams, app, frame: int) -> np.ndarray:
        c = self.cfg
        n, m = len(T), len(dets)
        if n == 0 or m == 0:
            return np.zeros((n, m))
        boxes = np.array([d.bbox for d in dets], float)
        iou = iou_matrix(np.array([t.pred_bbox for t in T]), boxes)
        C_iou = 1.0 - iou
        have_xy = det_xy is not None and c["use_bev"]
        if have_xy:
            pred = np.array([t.pred_xy if t.pred_xy is not None else (np.nan, np.nan) for t in T], float)
            D = np.linalg.norm(pred[:, None, :] - det_xy[None, :, :], axis=2)
            Dn = np.clip(D / c["d_norm"], 0, 1)
            usable = np.isfinite(Dn)
            wd, wi = c["w_dist"], (c["w_iou"] if c["use_iou"] else 0.0)
            C = np.where(usable, (wd * np.nan_to_num(Dn) + wi * C_iou) / max(wd + wi, 1e-9), C_iou)
            # gating vật lý theo quan sát cuối: v ≤ v_max
            for i, t in enumerate(T):
                lx = t.last_xy
                if lx is None:
                    continue
                gate = c["v_max"] * (frame - t.last_xy_frame) * self.dt + c["gate_margin"]
                d_last = np.linalg.norm(det_xy - lx, axis=1)
                C[i, np.isfinite(d_last) & (d_last > gate)] = np.inf
            # cặp không có toạ độ & không chồng lấn -> loại
            C[~usable & (iou <= 0)] = np.inf
        else:
            C = C_iou.copy()
            C[iou <= 0] = np.inf
        if c["use_team"] and teams is not None and c["w_team"] > 0:
            tt = np.array([t.team for t in T])
            dt_ = np.asarray(teams)
            diff = (tt[:, None] != dt_[None, :]) & (tt[:, None] != TEAM_UNKNOWN) & (dt_[None, :] != TEAM_UNKNOWN)
            C = C + c["w_team"] * diff
        if c["use_app"] and app is not None and c["w_app"] > 0:
            ta = [t.app for t in T]
            if all(a is not None for a in ta):
                k = c["hist_dim"] if c["use_reid"] else None
                C = C + c["w_app"] * hist_distance(np.array(ta)[:, :k], np.asarray(app)[:, :k])
        if c["use_reid"] and app is not None and c["w_reid"] > 0:
            ta = [t.app for t in T]
            if all(a is not None for a in ta):
                C = C + c["w_reid"] * cosine_distance(np.array(ta)[:, c["hist_dim"]:],
                                                      np.asarray(app)[:, c["hist_dim"]:])
        if c["use_ocm"] and have_xy and c["w_ocm"] > 0:
            C = C + c["w_ocm"] * ocm_cost(T, det_xy, c["ocm_delta"], c["ocm_min_speed"])
        return C

    # ───────────────────────── update ─────────────────────────
    def update(self, frame_id: int, detections: Sequence[Detection], H=None, teams=None, appearance=None):
        c = self.cfg
        self.frame_count += 1
        Hv = H if valid_H(H) else None
        H_m2img = np.linalg.inv(Hv) if Hv is not None else None
        for t in self.tracks:
            t.predict(H_m2img)

        dets = list(detections)
        teams = list(teams) if teams is not None else [TEAM_UNKNOWN] * len(dets)
        app = None if appearance is None else np.asarray(appearance, float)
        det_xy, det_R = det_pitch_coords(dets, Hv, c["sigma_px"])
        conf = np.array([d.conf for d in dets])
        idx_hi = np.where(conf >= c["high_thresh"])[0] if len(dets) else np.array([], int)
        idx_lo = (np.where((conf >= c["low_thresh"]) & (conf < c["high_thresh"]))[0]
                  if (len(dets) and c["two_stage"]) else np.array([], int))

        def sub(idx):
            return ([dets[i] for i in idx], None if det_xy is None else det_xy[idx],
                    [teams[i] for i in idx], None if app is None else app[idx])

        matched: list[tuple[int, int]] = []          # (track_idx, det_idx toàn cục)
        # Tầng 1
        d1, xy1, tm1, ap1 = sub(idx_hi)
        C1 = self.cost_matrix(self.tracks, d1, xy1, tm1, ap1, frame_id)
        m1, um_t, um_d = linear_assignment(C1, c["match_thresh"])
        matched += [(ti, idx_hi[di]) for ti, di in m1]
        rem_hi = idx_hi[um_d]
        # Tầng 2 (low conf) - chỉ với track vừa bám ở frame trước
        if len(idx_lo) and len(um_t):
            cand = np.array([ti for ti in um_t if self.tracks[ti].tsu == 1], int)
            if len(cand):
                d2, xy2, tm2, ap2 = sub(idx_lo)
                C2 = self.cost_matrix([self.tracks[i] for i in cand], d2, xy2, tm2, ap2, frame_id)
                m2, um_c, _ = linear_assignment(C2, c["match_thresh_low"])
                matched += [(cand[ti], idx_lo[di]) for ti, di in m2]
                um_t = np.setdiff1d(um_t, cand[m2[:, 0]] if len(m2) else [])
        # OCR
        if c["use_ocr"] and len(um_t) and len(rem_hi):
            T3 = [self.tracks[i] for i in um_t]
            d3, xy3, _, _ = sub(rem_hi)
            m3, _, um_d3 = ocr_associate(T3, d3, xy3 if c["use_bev"] else None, frame_id, self.fps,
                                         c["v_max"], c["gate_margin"], c["ocr_thresh"])
            # chặn khác đội
            ok = [(ti, di) for ti, di in m3 if not (c["use_team"] and T3[ti].team != TEAM_UNKNOWN
                                                    and teams[rem_hi[di]] != TEAM_UNKNOWN
                                                    and T3[ti].team != teams[rem_hi[di]])]
            matched += [(um_t[ti], rem_hi[di]) for ti, di in ok]
            used = {rem_hi[di] for _, di in ok}
            rem_hi = np.array([i for i in rem_hi if i not in used], int)

        self.match_log = {}
        for ti, di in matched:
            xy = None if det_xy is None or not np.all(np.isfinite(det_xy[di])) else det_xy[di]
            self.tracks[ti].update(dets[di], frame_id, xy, None if xy is None else det_R[di], teams[di],
                                   None if app is None else app[di], oru=c["use_oru"])
            self.match_log[int(di)] = (self.tracks[ti].id, self.tracks[ti].velocity)
        for di in rem_hi:
            if dets[di].conf < c["new_track_thresh"]:
                continue
            xy = None if det_xy is None or not np.all(np.isfinite(det_xy[di])) else det_xy[di]
            self.tracks.append(PitchTrack(self._next_id, dets[di], frame_id, xy,
                                          None if xy is None else det_R[di], self.dt, c, teams[di],
                                          None if app is None else app[di]))
            self.match_log[int(di)] = (self._next_id, np.zeros(2))
            self._next_id += 1

        out = []
        for t in self.tracks:
            confirmed = t.hits >= c["min_hits"] or self.frame_count <= c["min_hits"]
            if t.tsu == 0 and confirmed:
                out.append(t.to_track(frame_id, predicted=False))
            elif c["output_predicted"] and confirmed and 0 < t.tsu <= 5:
                out.append(t.to_track(frame_id, predicted=True))
        self.tracks = [t for t in self.tracks if t.tsu <= c["max_age"]
                       and not (t.hits < c["min_hits"] and t.tsu > 2)]   # bỏ track tạm bị mất sớm
        return out
