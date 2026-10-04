"""Đặc trưng màu áo cho mỗi detection (dùng cho cost màu áo / node & edge feature GNN).

Histogram HSV vùng thân áo (15–50% chiều cao bbox), bỏ pixel cỏ, 16 bin H × 3 bin S = 48 chiều, tổng = 1.
Đây KHÔNG phải team classifier (Task 4.x của M3) - chỉ là đặc trưng thô.

    python -m soccer_tracking.appearance --video data/videos/clip01.mp4
        -> outputs/clip01/appearance/appearance.npy  (N_det, 48), cùng thứ tự dòng detections_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

N_H, N_S = 16, 3
DIM = N_H * N_S


def torso_hist(frame: np.ndarray, bbox, top: float = 0.15, bottom: float = 0.5) -> np.ndarray:
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bh, bw = y2 - y1, x2 - x1
    xa, xb = int(max(0, x1 + 0.15 * bw)), int(min(w_img, x2 - 0.15 * bw))
    ya, yb = int(max(0, y1 + top * bh)), int(min(h_img, y1 + bottom * bh))
    if xb - xa < 2 or yb - ya < 2:
        return np.full(DIM, 1.0 / DIM, np.float32)
    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 40) & (hsv[:, 2] >= 40)
    px = hsv[~grass]
    if len(px) < 5:
        return np.full(DIM, 1.0 / DIM, np.float32)
    hb = np.minimum(px[:, 0] * N_H // 180, N_H - 1)
    sb = np.minimum(px[:, 1] * N_S // 256, N_S - 1)
    hist = np.bincount(hb * N_S + sb, minlength=DIM).astype(np.float32)
    return hist / hist.sum()


def compute_for_video(video: Path, dets_by_frame: dict) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    out = {}
    n = max(dets_by_frame) + 1 if dets_by_frame else 0
    for f in tqdm(range(n), desc="appearance", unit="frame"):
        ok, frame = cap.read()
        if not ok:
            break
        out[f] = np.array([torso_hist(frame, d.bbox) for d in dets_by_frame.get(f, [])], np.float32).reshape(-1, DIM)
    cap.release()
    return out


def flatten(app_by_frame: dict, dets_by_frame: dict) -> np.ndarray:
    rows = [app_by_frame[f][i] for f in sorted(dets_by_frame) for i in range(len(dets_by_frame[f]))]
    return np.array(rows, np.float32).reshape(-1, DIM)


def unflatten(A: np.ndarray, dets_by_frame: dict) -> dict[int, np.ndarray]:
    out, r = {}, 0
    for f in sorted(dets_by_frame):
        k = len(dets_by_frame[f])
        out[f] = A[r:r + k]
        r += k
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Histogram màu áo cho mỗi detection")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--detections", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    from .io import load_detections
    det = a.detections or Path("outputs") / a.video.stem / "step1" / "detections_v2.parquet"
    dets, _ = load_detections(det)
    A = flatten(compute_for_video(a.video, dets), dets)
    out = a.out or Path("outputs") / a.video.stem / "appearance" / "appearance.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, A)
    print(f"✅ {out}  {A.shape}")


if __name__ == "__main__":
    main()
