"""Nối tracklet dài hạn (offline) bằng ReID: ghép các track ID bị đứt của CÙNG một cầu thủ.

Tracker online (D, GNN) chỉ giữ track đã mất trong `max_age` = 30 frame (1.2 s). Cầu thủ ra khỏi khung lâu hơn thì
quay lại với ID mới: trên SoccerNet-GSR 56 % danh tính bị như vậy, nên heatmap "của một ID" chỉ là ~79 % thời gian
của cầu thủ. Bước này chạy SAU tracker, trên toàn bộ video (heatmap vốn tính offline):

1. Mỗi tracklet: khoảng frame, vị trí sân lúc đầu/cuối, đội, vai trò (trọng tài / cầu thủ), đặc trưng ngoại hình
   trung bình (ReID hoặc histogram màu) của các detection không bị người khác che.
2. Gộp dần (agglomerative) hai cụm giống nhau nhất (cosine của đặc trưng trung bình) khi:
   - không trùng thời gian (một người không thể có 2 bbox cùng lúc),
   - đi kịp: khoảng cách sân giữa điểm cuối đoạn trước và điểm đầu đoạn sau ≤ v_max·Δt + margin,
   - cùng vai trò, và cùng đội khi cả hai đã biết đội,
   - độ giống ≥ `thresh`.
3. Mỗi cụm nhận chung một track_id (ID nhỏ nhất trong cụm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .assoc import iou_matrix

DEFAULTS = dict(thresh=0.6, v_max=8.0, margin=5.0, min_len=5, max_gap_s=None, occ_thresh=0.3, feature="reid",
                fps=25.0)


@dataclass
class Tracklet:
    tid: int
    start: int
    end: int
    xy_start: np.ndarray
    xy_end: np.ndarray
    group: str                 # "referee" | "player"
    team: int                  # -1 chưa biết
    emb: np.ndarray | None     # đặc trưng trung bình (chưa chuẩn hoá)
    weight: float              # số detection dùng cho emb
    members: list[int] = field(default_factory=list)


def _occlusion(boxes: np.ndarray) -> np.ndarray:
    from ..reid.crops import occlusion
    return occlusion(boxes)


def row_features(tracks: pd.DataFrame, dets_by_frame: dict, feat_by_frame: dict, occ_thresh: float = 0.3,
                 iou_thr: float = 0.5):
    """Đặc trưng của detection khớp với từng dòng track (IoU lớn nhất ≥ iou_thr) + cờ 'bị che'."""
    D = next((v.shape[1] for v in feat_by_frame.values() if len(v)), 0)
    F = np.full((len(tracks), D), np.nan, np.float32)
    occ = np.ones(len(tracks), bool)
    for f, idx in tracks.groupby("frame_id").indices.items():
        lst = dets_by_frame.get(int(f), [])
        if not lst:
            continue
        db = np.array([d.bbox for d in lst], float)
        tb = tracks.iloc[idx][["x1", "y1", "x2", "y2"]].to_numpy(float)
        iou = iou_matrix(tb, db)
        j = iou.argmax(1)
        ok = iou[np.arange(len(idx)), j] >= iou_thr
        o = _occlusion(db) > occ_thresh
        F[idx[ok]] = feat_by_frame[int(f)][j[ok]]
        occ[idx[ok]] = o[j[ok]]
    return F, occ


def build_tracklets(tracks: pd.DataFrame, F: np.ndarray, occ: np.ndarray, class_names: dict[int, str],
                    k_end: int = 5) -> list[Tracklet]:
    out = []
    for tid, idx in tracks.groupby("track_id").indices.items():
        g = tracks.iloc[idx].sort_values("frame_id")
        order = np.argsort(tracks.frame_id.to_numpy()[idx], kind="stable")
        idx = idx[order]
        xy = g[["X_m", "Y_m"]].to_numpy(float)
        fin = np.all(np.isfinite(xy), axis=1)
        xs = np.nanmedian(xy[fin][:k_end], axis=0) if fin.any() else np.full(2, np.nan)
        xe = np.nanmedian(xy[fin][-k_end:], axis=0) if fin.any() else np.full(2, np.nan)
        cls = g.class_id.mode().iloc[0] if len(g) else -1
        group = "referee" if class_names.get(int(cls), "") == "referee" else "player"
        teams = g.team_id[g.team_id >= 0]
        team = int(teams.mode().iloc[0]) if len(teams) and group == "player" else -1
        f = F[idx]
        has = np.all(np.isfinite(f), axis=1)
        use = has & ~occ[idx]
        if not use.any():
            use = has
        emb = f[use].mean(0) if use.any() else None
        out.append(Tracklet(int(tid), int(g.frame_id.iloc[0]), int(g.frame_id.iloc[-1]), xs, xe, group, team, emb,
                            float(use.sum()), [int(tid)]))
    return out


class _Cluster:
    def __init__(self, t: Tracklet):
        self.parts = [t]
        self.emb = None if t.emb is None else t.emb * t.weight
        self.w = t.weight
        self.team = t.team
        self.group = t.group

    def mean(self):
        return None if self.emb is None or self.w <= 0 else self.emb / self.w

    def absorb(self, o: _Cluster):
        self.parts = sorted(self.parts + o.parts, key=lambda t: t.start)
        if o.emb is not None:
            self.emb = o.emb if self.emb is None else self.emb + o.emb
            self.w += o.w
        if self.team < 0:
            self.team = o.team


def _feasible(a: _Cluster, b: _Cluster, p: dict) -> bool:
    if a.group != b.group or (a.team >= 0 and b.team >= 0 and a.team != b.team):
        return False
    parts = sorted([(t, 0) for t in a.parts] + [(t, 1) for t in b.parts], key=lambda x: x[0].start)
    for (t1, c1), (t2, c2) in zip(parts[:-1], parts[1:], strict=True):
        if t2.start <= t1.end:                      # trùng thời gian (kể cả hai đoạn cùng cụm: không xảy ra)
            return False
        if c1 == c2:
            continue
        gap = (t2.start - t1.end) / p["fps"]
        if p["max_gap_s"] is not None and gap > p["max_gap_s"]:
            return False
        if np.all(np.isfinite(t1.xy_end)) and np.all(np.isfinite(t2.xy_start)):
            if np.linalg.norm(t2.xy_start - t1.xy_end) > p["v_max"] * gap + p["margin"]:
                return False
    return True


def _sim(a: _Cluster, b: _Cluster, kind: str) -> float:
    ma, mb = a.mean(), b.mean()
    if ma is None or mb is None:
        return -np.inf
    if kind == "hist":                              # histogram intersection
        return float(np.minimum(ma / max(ma.sum(), 1e-9), mb / max(mb.sum(), 1e-9)).sum())
    return float(ma @ mb / max(np.linalg.norm(ma) * np.linalg.norm(mb), 1e-9))


def merge_tracklets(tracklets: list[Tracklet], **params) -> dict[int, int]:
    """Trả về {track_id cũ: track_id mới}."""
    p = {**DEFAULTS, **params}
    long_ = [t for t in tracklets if (t.end - t.start + 1) >= p["min_len"] and t.emb is not None]
    C = [_Cluster(t) for t in long_]
    n = len(C)
    S = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            if _feasible(C[i], C[j], p):
                S[i, j] = S[j, i] = _sim(C[i], C[j], p["feature"])
    alive = np.ones(n, bool)
    while n:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] < p["thresh"]:
            break
        C[i].absorb(C[j])
        alive[j] = False
        S[j, :] = S[:, j] = -np.inf
        for k in np.where(alive)[0]:
            if k != i:
                S[i, k] = S[k, i] = _sim(C[i], C[k], p["feature"]) if _feasible(C[i], C[k], p) else -np.inf
    mapping = {t.tid: t.tid for t in tracklets}
    for c, a in zip(C, alive, strict=True):
        if a:
            new = min(t.tid for t in c.parts)
            for t in c.parts:
                mapping[t.tid] = new
    return mapping


def merge_tracks(tracks: pd.DataFrame, dets_by_frame: dict, feat_by_frame: dict, class_names: dict[int, str],
                 **params) -> tuple[pd.DataFrame, dict]:
    """tracks.csv -> tracks.csv đã nối ID + thống kê."""
    p = {**DEFAULTS, **params}
    if len(tracks) == 0 or feat_by_frame is None:
        return tracks, {"n_ids_before": int(tracks.track_id.nunique()) if len(tracks) else 0, "n_merged": 0}
    F, occ = row_features(tracks, dets_by_frame, feat_by_frame, p["occ_thresh"])
    tl = build_tracklets(tracks, F, occ, class_names)
    mapping = merge_tracklets(tl, **p)
    out = tracks.copy()
    out["track_id"] = out.track_id.map(mapping).astype(tracks.track_id.dtype)
    out = out.sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
    stats = {"n_ids_before": len(tl), "n_ids_after": int(out.track_id.nunique()),
             "n_merged": len(tl) - int(out.track_id.nunique())}
    return out, stats
