"""Interface chung của toàn pipeline (Task 0.2).

MỌI module (detect, homography, tracker, team classifier, analytics) chỉ trao đổi
dữ liệu qua 2 dataclass dưới đây. Đổi field ở đây = đổi interface của cả nhóm
-> bắt buộc PR có review của C1 + C2 (xem CONTRIBUTING.md).

Quy ước chung:
- frame_id: 0-based, đúng thứ tự cv2.VideoCapture đọc ra.
- bbox: (x1, y1, x2, y2) pixel, float, hệ toạ độ ảnh gốc (không phải imgsz của YOLO).
- Toạ độ sân (pitch): mét, gốc (0, 0) = góc trên-trái sân trên minimap,
  X dọc theo chiều dài 105 m, Y dọc theo chiều rộng 68 m.
- team_id: 0 / 1 = hai đội, 2 = trọng tài, -1 = chưa biết.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCHEMA_VERSION = "2.0"

TEAM_UNKNOWN = -1
TEAM_REFEREE = 2

BBox = tuple[float, float, float, float]


def _foot_point(bbox: BBox) -> tuple[float, float]:
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


@dataclass(slots=True)
class Detection:
    """Một bbox do detector (Step 1) sinh ra. KHÔNG chứa ảnh crop."""

    frame_id: int
    bbox: BBox                 # (x1, y1, x2, y2) pixel
    conf: float                # điểm tin cậy YOLO [0, 1]
    class_id: int              # index theo model.names
    class_name: str = ""
    det_id: int = -1           # thứ tự bbox trong frame (0..n-1), dùng để tham chiếu

    @property
    def foot_point(self) -> tuple[float, float]:
        """Tâm cạnh đáy bbox (u, v) - input cho Homography."""
        return _foot_point(self.bbox)

    @property
    def wh(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1, y2 - y1)

    def crop(self, frame: np.ndarray, pad: int = 10) -> np.ndarray:
        """Cắt crop từ frame gốc khi cần (team classifier...). Thay cho trường crop cũ."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bbox
        return frame[
            max(0, int(y1) - pad): min(h, int(y2) + pad),
            max(0, int(x1) - pad): min(w, int(x2) + pad),
        ].copy()

    def torso_crop(self, frame: np.ndarray, top: float = 0.15, bottom: float = 0.5) -> np.ndarray:
        """Vùng thân áo (mặc định 15%–50% chiều cao bbox, bỏ đầu) cho Torso Team Classifier."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bbox
        bh = y2 - y1
        ty1, ty2 = int(y1 + top * bh), int(y1 + bottom * bh)
        return frame[max(0, ty1): min(h, ty2), max(0, int(x1)): min(w, int(x2))].copy()


@dataclass(slots=True)
class Track:
    """Trạng thái của một track tại một frame - output của tracker, 1 dòng trong tracks.csv."""

    frame_id: int
    track_id: int                          # >= 1, duy nhất trong cả clip
    bbox: BBox                             # bbox pixel (detection khớp hoặc KF dự đoán)
    conf: float                            # conf của detection khớp; 0.0 nếu chỉ dự đoán
    class_id: int
    team_id: int = TEAM_UNKNOWN
    pitch_xy: tuple[float, float] | None = None   # (X_m, Y_m); None nếu chưa có H
    is_predicted: bool = False             # True = không có detection khớp ở frame này

    @property
    def foot_point(self) -> tuple[float, float]:
        return _foot_point(self.bbox)

    def to_row(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        u, v = self.foot_point
        X, Y = self.pitch_xy if self.pitch_xy is not None else (np.nan, np.nan)
        return {
            "frame_id": self.frame_id, "track_id": self.track_id,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "conf": self.conf, "class_id": self.class_id, "team_id": self.team_id,
            "u": u, "v": v, "X_m": X, "Y_m": Y,
            "is_predicted": int(self.is_predicted),
        }


# Thứ tự cột cố định của file detections (parquet/pkl) và tracks.csv
DETECTION_COLUMNS: dict[str, str] = {
    "frame_id": "int32",
    "det_id": "int16",
    "x1": "float32", "y1": "float32", "x2": "float32", "y2": "float32",
    "conf": "float32",
    "class_id": "int16",
    "class_name": "string",
}

TRACK_COLUMNS: dict[str, str] = {
    "frame_id": "int32",
    "track_id": "int32",
    "x1": "float32", "y1": "float32", "x2": "float32", "y2": "float32",
    "conf": "float32",
    "class_id": "int16",
    "team_id": "int8",
    "u": "float32", "v": "float32",
    "X_m": "float32", "Y_m": "float32",
    "is_predicted": "int8",
}
