"""SORT tự cài - KF [u,v,s,r,u',v',s'] + Hungarian trên IoU (Task 3.3, baseline cổ điển trên PIXEL).

Có tuỳ chọn `two_stage` (ghép tầng 2 với detection conf thấp kiểu ByteTrack) để so sánh công bằng
với ByteTrack của Ultralytics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..types import TEAM_UNKNOWN, Detection, Track
from .assoc import iou_matrix, linear_assignment
from .base import BaseTracker, valid_H
from .kalman import sort_kf, sort_predict, x_to_xyxy, xyxy_to_z


class _SortTrack:
    def __init__(self, tid: int, det: Detection):
        self.id = tid
        self.kf = sort_kf(det.bbox)
        self.hits, self.age, self.tsu = 1, 0, 0       # tsu = time since update
        self.hit_streak = 1
        self.det = det
        self.pred = np.asarray(det.bbox, float)

    def predict(self) -> np.ndarray:
        self.pred = sort_predict(self.kf)
        self.age += 1
        if self.tsu > 0:
            self.hit_streak = 0
        self.tsu += 1
        return self.pred

    def update(self, det: Detection):
        self.kf.update(xyxy_to_z(det.bbox))
        self.det, self.tsu = det, 0
        self.hits += 1
        self.hit_streak += 1


class SortTracker(BaseTracker):
    name = "sort"

    def __init__(self, fps: float = 25.0, det_thresh: float = 0.5, iou_thresh: float = 0.3, max_age: int = 30,
                 min_hits: int = 3, two_stage: bool = False, low_thresh: float = 0.1, iou_thresh_low: float = 0.5,
                 output_predicted: bool = False, **kw):
        super().__init__(fps, **kw)
        self.det_thresh, self.iou_thresh, self.max_age, self.min_hits = det_thresh, iou_thresh, max_age, min_hits
        self.two_stage, self.low_thresh, self.iou_thresh_low = two_stage, low_thresh, iou_thresh_low
        self.output_predicted = output_predicted
        self.reset()

    def reset(self):
        self.tracks: list[_SortTrack] = []
        self._next_id = 1
        self.frame_count = 0

    def update(self, frame_id: int, detections: Sequence[Detection], H=None, teams=None, appearance=None):
        self.frame_count += 1
        for t in self.tracks:
            t.predict()
        self.tracks = [t for t in self.tracks if np.all(np.isfinite(t.pred))]
        dets = list(detections)
        conf = np.array([d.conf for d in dets])
        hi = np.where(conf >= self.det_thresh)[0] if len(dets) else np.array([], int)
        lo = np.where((conf >= self.low_thresh) & (conf < self.det_thresh))[0] if (len(dets) and self.two_stage) \
            else np.array([], int)

        preds = np.array([t.pred for t in self.tracks]).reshape(-1, 4)
        boxes = np.array([d.bbox for d in dets], float).reshape(-1, 4)
        cost = 1 - iou_matrix(preds, boxes[hi])
        m1, um_t, um_d = linear_assignment(cost, 1 - self.iou_thresh)
        for ti, di in m1:
            self.tracks[ti].update(dets[hi[di]])
        if len(lo) and len(um_t):
            cost2 = 1 - iou_matrix(preds[um_t], boxes[lo])
            m2, um_t2, _ = linear_assignment(cost2, 1 - self.iou_thresh_low)
            for ti, di in m2:
                self.tracks[um_t[ti]].update(dets[lo[di]])
            um_t = um_t[um_t2]
        for di in um_d:
            self.tracks.append(_SortTrack(self._next_id, dets[hi[di]]))
            self._next_id += 1

        out = []
        Hv = H if valid_H(H) else None
        for t in self.tracks:
            show = t.tsu == 0 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)
            pred_show = self.output_predicted and t.tsu > 0 and t.hits >= self.min_hits
            if show or pred_show:
                bbox = t.det.bbox if t.tsu == 0 else tuple(x_to_xyxy(t.kf.x))
                tr = Track(frame_id, t.id, tuple(float(v) for v in bbox), float(t.det.conf if t.tsu == 0 else 0.0),
                           t.det.class_id, TEAM_UNKNOWN, None, t.tsu > 0)
                if Hv is not None:
                    from ..homography.geometry import pixel2meter
                    tr.pitch_xy = tuple(pixel2meter(tr.foot_point, Hv)[0])
                out.append(tr)
        self.tracks = [t for t in self.tracks if t.tsu <= self.max_age]
        return out
