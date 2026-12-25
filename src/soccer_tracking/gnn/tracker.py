"""GNN tracker online (Task 3.12) - cùng interface `tracker.update(dets, H, team)` với tracker cổ điển.

Mỗi frame t:
  1. Dự đoán mọi track bằng pitch-KF (motion prior, dùng cho gating + OCR).
  2. Dựng đồ thị cửa sổ K frame: node = quan sát của các track trong (t−K, t) + detection hiện tại.
  3. MPNN chấm điểm cạnh p(i, j) ; điểm track–det = max_{node i của track} p(i, j).
  4. Gating vật lý (v ≤ v_max) -> cost = 1 − điểm -> Hungarian (tầng conf cao, rồi conf thấp với ngưỡng chặt hơn).
  5. Track/det còn thừa -> OCR (dùng lại `tracking.oc.ocr_associate`) để nối track mất lâu hơn K frame.
  6. Sinh/xoá track (new_track_thresh, max_age) như tracker cổ điển.

`appearance` mỗi detection = [histogram màu (app_dim) | ReID (reid_dim, tuỳ chọn)] (tracking/run.py ghép khi seq có
reid.npy). Checkpoint không dùng ReID chỉ đọc phần histogram.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..tracking.assoc import linear_assignment
from ..tracking.base import BaseTracker, valid_H
from ..tracking.oc import ocr_associate
from ..tracking.track_state import PitchTrack, det_pitch_coords
from ..types import TEAM_UNKNOWN, Detection
from .graph import GraphConfig, NodeTable, to_pyg
from .model import load_checkpoint

DEFAULTS = dict(window=None, k_neighbors=None, edge_thresh=0.5, edge_thresh_low=0.7, high_thresh=0.5,
                low_thresh=0.1, new_track_thresh=0.6, max_age=30, min_hits=3, use_ocr=True, v_max=10.0,
                gate_margin=1.5, ocr_thresh=0.8, sigma_a=3.0, sigma_m=0.5, sigma_px=3.0, use_oru=True,
                output_predicted=False, device="cpu", checkpoint=None,
                low_last_only=False)      # True = tầng conf thấp chỉ xét track vừa bám ở frame trước (như PitchTracker)


class GNNTracker(BaseTracker):
    name = "gnn"

    def __init__(self, fps: float = 25.0, **params):
        cfg = {**DEFAULTS, **{k: v for k, v in params.items() if v is not None}}
        super().__init__(fps, **cfg)
        self.cfg = cfg
        if not cfg["checkpoint"]:
            raise ValueError("GNNTracker cần checkpoint (train bằng soccer_tracking.gnn.train)")
        self.model, ck = load_checkpoint(cfg["checkpoint"], cfg["device"])
        g = dict(ck["graph_cfg"])
        if cfg["window"]:
            g["window"] = int(cfg["window"])
        if cfg["k_neighbors"]:
            g["k_neighbors"] = int(cfg["k_neighbors"])
        g["fps"] = fps
        self.gcfg = GraphConfig(**g)
        self.dt = 1.0 / fps
        self.reset()

    def reset(self):
        self.tracks: list[PitchTrack] = []
        self._next_id = 1
        self.frame_count = 0
        self.last_scores = None

    # ───── đồ thị ─────
    def _history(self, frame: int):
        K = self.gcfg.window
        rows, owner = [], []
        for ti, t in enumerate(self.tracks):
            for o in t.obs:
                if frame - K < o.frame < frame and o.node is not None:
                    rows.append(o)
                    owner.append(ti)
        return rows, np.array(owner, int)

    def _split(self, a):
        """[hist | reid] -> (hist (n, D), reid (n, R) | None)."""
        D, R = self.gcfg.app_dim, self.gcfg.reid_dim
        a = np.asarray(a, float).reshape(len(a), -1)
        if a.shape[1] == 0:
            a = np.full((len(a), D), 1.0 / D)
        reid = a[:, D:D + R] if self.gcfg.use_reid and a.shape[1] >= D + R else None
        return a[:, :D], reid

    def _table(self, obs_rows, dets, det_xy, frame, teams, app) -> NodeTable:
        D = self.gcfg.app_dim
        nh = len(obs_rows)
        fr = np.r_[[o.frame for o in obs_rows], np.full(len(dets), frame)].astype(int)
        bb = np.array([o.bbox for o in obs_rows] + [d.bbox for d in dets], float).reshape(-1, 4)
        cf = np.array([o.conf for o in obs_rows] + [d.conf for d in dets], float)
        xy_h = [o.xy if o.xy is not None else (np.nan, np.nan) for o in obs_rows]
        xy_d = det_xy if det_xy is not None else np.full((len(dets), 2), np.nan)
        xy = np.array(list(xy_h) + list(xy_d), float).reshape(-1, 2)
        vel = np.array([o.node["vel"] for o in obs_rows] + [(np.nan, np.nan)] * len(dets), float).reshape(-1, 2)
        full = [o.app if o.app is not None else np.full(D, 1.0 / D) for o in obs_rows]
        full += list(app) if app is not None else [np.full(D, 1.0 / D)] * len(dets)
        width = max(len(x) for x in full) if full else D
        full = np.array([np.r_[x, np.zeros(width - len(x))] for x in full], float).reshape(-1, width)
        hist, reid = self._split(full)
        if self.gcfg.use_reid and reid is None and not getattr(self, "_warned", False):
            print("⚠️  GNN được train với ReID nhưng sequence không có reid.npy -> ReID = 0")
            self._warned = True
        tm = np.array([o.node["team"] for o in obs_rows] + list(teams), int)
        _ = nh
        return NodeTable(fr, bb, cf, xy, vel, hist if self.gcfg.use_app else None, tm, None, reid)

    @torch.no_grad()
    def _scores(self, frame, dets, det_xy, teams, app):
        rows, owner = self._history(frame)
        n_t = len(self.tracks)
        S = np.zeros((n_t, len(dets)))
        if not rows or not dets:
            return S
        nt = self._table(rows, dets, det_xy, frame, teams, app)
        data = to_pyg(nt, self.gcfg, with_labels=False)
        if data.edge_index.shape[1] == 0:
            return S
        p = torch.sigmoid(self.model(data.x, data.edge_index, data.edge_attr)[-1]).numpy()
        src, dst = data.edge_index.numpy()
        nh = len(rows)
        m = (src < nh) & (dst >= nh)
        for s_, d_, pp in zip(src[m], dst[m] - nh, p[m], strict=True):
            ti = owner[s_]
            if pp > S[ti, d_]:
                S[ti, d_] = pp
        return S

    def _gate(self, S, frame, det_xy):
        if det_xy is None:
            return S
        c = self.cfg
        for i, t in enumerate(self.tracks):
            lx = t.last_xy
            if lx is None:
                continue
            gate = c["v_max"] * (frame - t.last_xy_frame) * self.dt + c["gate_margin"]
            d = np.linalg.norm(det_xy - lx, axis=1)
            S[i, np.isfinite(d) & (d > gate)] = 0.0
        return S

    # ───── update ─────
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

        S = self._gate(self._scores(frame_id, dets, det_xy, teams, app), frame_id, det_xy)
        self.last_scores = S
        hi = np.where(conf >= c["high_thresh"])[0] if len(dets) else np.array([], int)
        lo = np.where((conf >= c["low_thresh"]) & (conf < c["high_thresh"]))[0] if len(dets) else np.array([], int)
        matched = []
        m1, um_t, um_d = linear_assignment(1 - S[:, hi], 1 - c["edge_thresh"])
        matched += [(ti, hi[di]) for ti, di in m1]
        rem_hi = hi[um_d]
        cand = np.array([i for i in um_t if self.tracks[i].tsu == 1], int) if c["low_last_only"] else um_t
        if len(lo) and len(cand):
            m2, _, _ = linear_assignment(1 - S[np.ix_(cand, lo)], 1 - c["edge_thresh_low"])
            matched += [(cand[ti], lo[di]) for ti, di in m2]
            um_t = np.setdiff1d(um_t, cand[m2[:, 0]] if len(m2) else [])
        if c["use_ocr"] and len(um_t) and len(rem_hi):
            T3 = [self.tracks[i] for i in um_t]
            m3, _, _ = ocr_associate(T3, [dets[i] for i in rem_hi], None if det_xy is None else det_xy[rem_hi],
                                         frame_id, self.fps, c["v_max"], c["gate_margin"], c["ocr_thresh"])
            # chặn khác đội khi cả hai bên đã biết đội (như PitchTracker)
            ok = [(ti, di) for ti, di in m3 if TEAM_UNKNOWN in (T3[ti].team, teams[rem_hi[di]])
                  or T3[ti].team == teams[rem_hi[di]]]
            matched += [(um_t[ti], rem_hi[di]) for ti, di in ok]
            rem_hi = np.setdiff1d(rem_hi, [rem_hi[di] for _, di in ok])

        for ti, di in matched:
            self._update_track(self.tracks[ti], dets[di], frame_id, det_xy, det_R, teams, app, di)
        for di in rem_hi:
            if dets[di].conf < c["new_track_thresh"]:
                continue
            xy = None if det_xy is None or not np.all(np.isfinite(det_xy[di])) else det_xy[di]
            t = PitchTrack(self._next_id, dets[di], frame_id, xy, None if xy is None else det_R[di], self.dt, c,
                           teams[di], None if app is None else app[di])
            t.obs[-1].node = {"vel": (np.nan, np.nan), "team": teams[di]}
            self.tracks.append(t)
            self._next_id += 1

        out = []
        for t in self.tracks:
            confirmed = t.hits >= c["min_hits"] or self.frame_count <= c["min_hits"]
            if t.tsu == 0 and confirmed:
                out.append(t.to_track(frame_id, predicted=False))
            elif c["output_predicted"] and confirmed and 0 < t.tsu <= 5:
                out.append(t.to_track(frame_id, predicted=True))
        self.tracks = [t for t in self.tracks if t.tsu <= c["max_age"] and not (t.hits < c["min_hits"] and t.tsu > 2)]
        return out

    def _update_track(self, t: PitchTrack, det, frame, det_xy, det_R, teams, app, di):
        xy = None if det_xy is None or not np.all(np.isfinite(det_xy[di])) else det_xy[di]
        t.update(det, frame, xy, None if xy is None else det_R[di], teams[di], None if app is None else app[di],
                 oru=self.cfg["use_oru"])
        v = t.velocity if t.kf is not None and t.hits >= 3 else np.array([np.nan, np.nan])
        t.obs[-1].node = {"vel": tuple(v), "team": teams[di]}
