"""Baseline ByteTrack của Ultralytics chạy trên detections có sẵn (Task 3.2) - KHÔNG chạy lại YOLO.

ByteTrack (Zhang et al., ECCV 2022): KF trên pixel [x, y, a, h], ghép IoU 2 tầng (conf cao rồi conf thấp).
Đây là baseline "A) ByteTrack pixel" cho bảng ablation của M4.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..types import TEAM_UNKNOWN, Detection, Track
from .base import BaseTracker, valid_H


class _Dets:
    """Giả lập ultralytics Boxes (numpy): có conf, cls, xyxy, xywh, hỗ trợ boolean indexing."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy.astype(np.float32).reshape(-1, 4)
        self.conf = conf.astype(np.float32).reshape(-1)
        self.cls = cls.astype(np.float32).reshape(-1)

    @property
    def xywh(self):
        x = self.xyxy
        return np.c_[(x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2, x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]]

    @property
    def data(self):
        return np.c_[self.xyxy, self.conf, self.cls]

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def _args(cfg: dict):
    from ultralytics.utils import IterableSimpleNamespace
    base = dict(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                track_buffer=30, match_thresh=0.8, fuse_score=True)
    base.update({k: v for k, v in cfg.items() if k in base or k in ("gmc_method", "proximity_thresh")})
    return IterableSimpleNamespace(**base)


class UltralyticsByteTrack(BaseTracker):
    name = "bytetrack"

    def __init__(self, fps: float = 25.0, **cfg):
        super().__init__(fps, **cfg)
        self.cfg = cfg
        self.reset()

    def reset(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = _args(self.cfg)
        try:                                   # ultralytics <= 8.3.x
            self.tracker = BYTETracker(args, frame_rate=int(round(self.fps)))
        except TypeError:                      # bản mới: frame_rate nằm trong args
            args.frame_rate = int(round(self.fps))
            self.tracker = BYTETracker(args)

    def update(self, frame_id: int, detections: Sequence[Detection], H=None, teams=None, appearance=None):
        dets = list(detections)
        xyxy = np.array([d.bbox for d in dets], float).reshape(-1, 4)
        res = _Dets(xyxy, np.array([d.conf for d in dets]), np.array([d.class_id for d in dets]))
        out = self.tracker.update(res)
        tracks = []
        Hv = H if valid_H(H) else None
        for row in np.asarray(out).reshape(-1, out.shape[1] if len(out) else 8):
            x1, y1, x2, y2, tid, score, cls, idx = row[:8]
            di = int(idx)
            # dùng bbox detection gốc (Ultralytics trả bbox đã qua KF cho track mới khớp)
            bbox = dets[di].bbox if 0 <= di < len(dets) else (x1, y1, x2, y2)
            tr = Track(frame_id, int(tid), tuple(float(v) for v in bbox), float(score), int(cls),
                       int(teams[di]) if teams is not None and 0 <= di < len(dets) else TEAM_UNKNOWN)
            if Hv is not None:
                from ..homography.geometry import pixel2meter
                tr.pitch_xy = tuple(float(v) for v in pixel2meter(tr.foot_point, Hv)[0])
            tracks.append(tr)
        return tracks
