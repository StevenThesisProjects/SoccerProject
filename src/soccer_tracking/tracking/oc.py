"""OC-SORT (Cao et al., CVPR 2023) - các thành phần dùng lại được (Task 3.6).

  * OCM - Observation-Centric Momentum: phạt cặp (track, det) có hướng lệch với hướng chuyển động
          QUAN SÁT của track (không dùng vận tốc KF dễ trôi).  -> `ocm_cost`
  * OCR - Observation-Centric Recovery: sau các tầng ghép chính, ghép lại track còn thừa với detection
          còn thừa bằng VỊ TRÍ QUAN SÁT CUỐI (không phải dự đoán KF) -> nối track sau che khuất. -> `ocr_associate`
  * ORU - Observation-centric Re-Update: xem `PitchTrack._oru`.

`ocr_associate` nhận danh sách PitchTrack nên GNNTracker gọi lại y hệt.
"""

from __future__ import annotations

import numpy as np

from .assoc import angle_cost, iou_matrix, linear_assignment
from .track_state import PitchTrack


def ocm_cost(tracks: list[PitchTrack], det_xy: np.ndarray | None, delta: int = 3,
             min_speed: float = 1.0) -> np.ndarray:
    """(N_track, N_det) trong [0, 1]; 0 nếu track đứng yên / thiếu toạ độ."""
    n, m = len(tracks), 0 if det_xy is None else len(det_xy)
    if n == 0 or m == 0:
        return np.zeros((n, m))
    dirs = np.zeros((n, 2))
    last = np.zeros((n, 2))
    valid = np.zeros(n, bool)
    for i, t in enumerate(tracks):
        od = t.observed_direction(delta)
        if od is not None and od[1] >= min_speed and t.last_xy is not None:
            dirs[i], last[i], valid[i] = od[0], t.last_xy, True
    c = angle_cost(dirs, last, np.nan_to_num(det_xy, nan=1e6), valid)
    if det_xy is not None:
        c[:, ~np.all(np.isfinite(det_xy), axis=1)] = 0.0
    return c


def ocr_associate(tracks: list[PitchTrack], dets, det_xy: np.ndarray | None, frame: int, fps: float,
                  v_max: float = 10.0, margin: float = 1.5, thresh: float = 0.8,
                  iou_thresh: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ghép track–det bằng quan sát cuối.

    - Có toạ độ sân: cost = d(last_obs, det) / gate, gate = v_max·Δt + margin; nhận nếu cost <= thresh.
    - Không có: cost = 1 - IoU(bbox quan sát cuối, det), nhận nếu IoU >= iou_thresh.
    Trả về (matches [ti, di], unmatched_tracks, unmatched_dets) theo chỉ số trong danh sách truyền vào.
    """
    n, m = len(tracks), len(dets)
    if n == 0 or m == 0:
        return np.empty((0, 2), int), np.arange(n), np.arange(m)
    cost = np.full((n, m), np.inf)
    boxes = np.array([d.bbox for d in dets], float)
    last_boxes = np.array([t.last.bbox for t in tracks])
    iou = iou_matrix(last_boxes, boxes)
    for i, t in enumerate(tracks):
        lx = t.last_xy
        if lx is not None and det_xy is not None:
            dt = (frame - t.last_xy_frame) / fps
            gate = v_max * dt + margin
            d = np.linalg.norm(det_xy - lx, axis=1) / gate
            ok = np.isfinite(d)
            cost[i, ok] = d[ok]
            nok = ~ok
            cost[i, nok] = np.where(iou[i, nok] >= iou_thresh, (1 - iou[i, nok]) * thresh, np.inf)
        else:
            cost[i] = np.where(iou[i] >= iou_thresh, (1 - iou[i]) * thresh, np.inf)
    return linear_assignment(cost, thresh)
