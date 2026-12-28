"""Interface tracker hoán đổi được (ByteTrack baseline, SORT, Pitch-plane KF, OC-SORT, GNN...).

Mọi tracker kế thừa BaseTracker và chỉ cần cài `update()`. Phần sau (team, analytics,
eval) chỉ đọc list[Track] / tracks.csv nên đổi thuật toán không phải sửa code khác.

v2 (Task 3.3): thêm tham số tuỳ chọn `appearance` (đặc trưng màu áo mỗi detection) - tương thích ngược.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import numpy as np

from ..types import Detection, Track


def valid_H(H) -> bool:
    return H is not None and np.all(np.isfinite(H))


class BaseTracker(ABC):
    name = "base"

    def __init__(self, fps: float = 25.0, **params):
        self.fps = fps
        self.params = params

    @abstractmethod
    def update(
        self,
        frame_id: int,
        detections: Sequence[Detection],
        H: np.ndarray | None = None,
        teams: Sequence[int] | None = None,
        appearance: np.ndarray | None = None,
    ) -> list[Track]:
        """Xử lý 1 frame.

        Args:
            frame_id: 0-based, gọi tăng dần, không bỏ frame (frame rỗng -> detections=[]).
            detections: toàn bộ detection của frame, KỂ CẢ conf thấp (tracker tự chia ngưỡng).
            H: homography 3x3 ảnh -> sân (mét) của frame này; None/NaN nếu chưa có.
            teams: team_id cho từng detection, cùng thứ tự với `detections`; None = chưa có.
            appearance: (N, D) đặc trưng màu áo, cùng thứ tự `detections`; None = không dùng.

        Returns:
            Các track đang active ở frame này (track_id >= 1).
        """

    def reset(self) -> None:  # noqa: B027
        """Xoá trạng thái (khi đổi clip/shot). Override nếu tracker có state."""


def run_tracker(
    tracker: BaseTracker,
    dets_by_frame: Mapping[int, Sequence[Detection]],
    H_per_frame: Mapping[int, np.ndarray] | np.ndarray | None = None,
    teams_by_frame: Mapping[int, Sequence[int]] | None = None,
    appearance_by_frame: Mapping[int, np.ndarray] | None = None,
    n_frames: int | None = None,
) -> list[Track]:
    """Chạy tracker trên toàn clip -> list[Track] (ghi ra bằng io.save_tracks_csv)."""
    tracker.reset()
    out: list[Track] = []
    n = n_frames if n_frames is not None else (max(dets_by_frame) + 1 if dets_by_frame else 0)
    for fid in range(n):
        H = None
        if H_per_frame is not None:
            if isinstance(H_per_frame, np.ndarray):
                H = H_per_frame[fid] if fid < len(H_per_frame) else None
            else:
                H = H_per_frame.get(fid)
        teams = teams_by_frame.get(fid) if teams_by_frame is not None else None
        app = appearance_by_frame.get(fid) if appearance_by_frame is not None else None
        out.extend(tracker.update(fid, dets_by_frame.get(fid, []), H=H, teams=teams, appearance=app))
    return out
