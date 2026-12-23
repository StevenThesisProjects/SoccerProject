"""Định dạng H_shots.json - homography calibration thủ công theo shot (Task 2.3).

{
  "schema_version": "1.0",
  "convention": "H: image pixel (u, v, 1) -> pitch metres (X, Y, 1)",
  "video": "data/videos/clip01.mp4", "frame_size": [1920, 1080], "n_frames": 218, "fps": 25.0,
  "pitch": {"length": 105.0, "width": 68.0},
  "shots": [
    {"shot_id": 0, "start": 0, "end": 217,                 # frame_id, bao gồm cả 2 đầu
     "anchors": [
        {"frame": 0, "H": [[...], [...], [...]],
         "points": [{"name": "half_top", "u": 428.0, "v": 325.0, "X": 52.5, "Y": 0.0, "inlier": true}, ...],
         "rmse_m": 0.31, "max_err_m": 0.55, "rmse_px": 1.9,
         "refined": true, "line_residual_px": 1.2, "created_at": "..."}]}
  ]
}

Một shot có thể có nhiều anchor (tái neo thủ công giữa shot khi camera pan xa / zoom mạnh).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

SHOTS_SCHEMA_VERSION = "1.0"


def new_shots(video: str, frame_size, n_frames: int, fps: float, cuts: list[int] | None = None,
              length: float = 105.0, width: float = 68.0) -> dict:
    starts = [0] + sorted(c for c in (cuts or []) if 0 < c < n_frames)
    ends = [s - 1 for s in starts[1:]] + [n_frames - 1]
    return {
        "schema_version": SHOTS_SCHEMA_VERSION,
        "convention": "H: image pixel (u, v, 1) -> pitch metres (X, Y, 1)",
        "video": str(video), "frame_size": [int(frame_size[0]), int(frame_size[1])],
        "n_frames": int(n_frames), "fps": float(fps),
        "pitch": {"length": float(length), "width": float(width)},
        "shots": [{"shot_id": i, "start": int(s), "end": int(e), "anchors": []}
                  for i, (s, e) in enumerate(zip(starts, ends, strict=True))],
    }


def load_shots(path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for sh in d["shots"]:
        for a in sh["anchors"]:
            a["H"] = np.asarray(a["H"], float)
    return d


def save_shots(d: dict, path) -> Path:
    def enc(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=enc), encoding="utf-8")
    return path


def shot_of(d: dict, frame_id: int) -> dict | None:
    for sh in d["shots"]:
        if sh["start"] <= frame_id <= sh["end"]:
            return sh
    return None


def put_anchor(d: dict, frame_id: int, H: np.ndarray, points: list[dict], stats: dict) -> dict:
    """Thêm/ghi đè anchor tại frame_id vào đúng shot."""
    sh = shot_of(d, frame_id)
    if sh is None:
        raise ValueError(f"frame {frame_id} không thuộc shot nào")
    sh["anchors"] = [a for a in sh["anchors"] if a["frame"] != frame_id]
    a = {"frame": int(frame_id), "H": np.asarray(H, float), "points": points,
         "created_at": dt.datetime.now().isoformat(timespec="seconds"), **stats}
    sh["anchors"].append(a)
    sh["anchors"].sort(key=lambda x: x["frame"])
    return a
