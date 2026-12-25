"""Video kiểm tra: khung màu theo ĐỘI + ID + minimap (chấm màu theo đội) - Task 4.4/4.5.
Dùng cho cả clip video và ảnh SoccerNet.

Màu (BGR): đội 0 = xanh dương, đội 1 = đỏ, trọng tài = vàng, chưa biết (-1) = xám.
Cột đọc từ tracks.csv: frame_id, track_id, x1..y2, team_id, X_m, Y_m.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..homography.pitch import Minimap

TEAM_BGR = {0: (255, 130, 20), 1: (50, 50, 235), 2: (0, 220, 255), -1: (150, 150, 150)}
TEAM_TAG = {0: "A", 1: "B", 2: "R", -1: "?"}


def _col(t: int) -> tuple[int, int, int]:
    return TEAM_BGR.get(int(t), TEAM_BGR[-1])


def render_video(frames: Iterator[np.ndarray], n: int, fps: float, tracks: pd.DataFrame, out_mp4: Path, title: str,
                 scale: float = 5.0, trail_s: float = 1.5, max_width: int | None = 1280,
                 on_frame: Callable[[int, np.ndarray], None] | None = None,
                 labels: dict[tuple[int, int], str] | None = None) -> Path:
    """Vẽ `n` frame đầu của `frames` + tracks -> mp4. max_width: thu nhỏ để file nhẹ (None = giữ nguyên).

    `labels`: {(frame, track_id): "chữ"} vẽ dưới khung (vd tốc độ km/h)."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    groups = tracks.groupby("frame_id").indices
    mm = Minimap(scale=scale, margin=3)
    trail: dict[int, list] = {}
    wr = None
    for f, img in zip(range(n), frames, strict=False):
        h, w = img.shape[:2]
        sc = 1.0 if (max_width is None or w <= max_width) else max_width / w
        board = mm.base()
        rows = tracks.iloc[groups.get(f, [])]
        counts = {0: 0, 1: 0, 2: 0, -1: 0}
        for r in rows.itertuples(index=False):
            t = int(r.team_id)
            counts[t if t in counts else -1] += 1
            c = _col(t)
            p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
            cv2.rectangle(img, p1, p2, c, 3 if t >= 0 else 2)
            cv2.putText(img, f"{int(r.track_id)}{TEAM_TAG.get(t, '?')}", (p1[0], max(16, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
            if labels is not None and (f, int(r.track_id)) in labels:
                cv2.putText(img, labels[(f, int(r.track_id))], (p1[0], p2[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2, cv2.LINE_AA)
            if np.isfinite(r.X_m) and np.isfinite(r.Y_m):
                trail.setdefault(int(r.track_id), []).append((f, r.X_m, r.Y_m, t))
        for pts in trail.values():
            pts[:] = [p for p in pts if f - p[0] < fps * trail_s]
            if pts and pts[-1][0] == f:
                xy = np.array([(p[1], p[2]) for p in pts])
                c = _col(pts[-1][3])
                if len(xy) > 1:
                    cv2.polylines(board, [mm.to_px(xy).astype(np.int32).reshape(-1, 1, 2)], False, c, 1, cv2.LINE_AA)
                q = mm.to_px(xy[-1:])[0]
                cv2.circle(board, (int(q[0]), int(q[1])), 5, c, -1, cv2.LINE_AA)
                cv2.circle(board, (int(q[0]), int(q[1])), 5, (255, 255, 255), 1, cv2.LINE_AA)
        bh, bw = board.shape[:2]
        if bh + 20 < h and bw + 20 < w:
            img[h - bh - 10:h - 10, w - bw - 10:w - 10] = board
        cv2.rectangle(img, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(img, f"{title} | frame {f} | A:{counts[0]} B:{counts[1]} R:{counts[2]} ?:{counts[-1]}", (14, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        if on_frame is not None:
            on_frame(f, img)
        if sc != 1.0:
            img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        if wr is None:
            wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        wr.write(img)
    if wr is not None:
        wr.release()
    return out_mp4


def video_frames(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield img
    finally:
        cap.release()


def image_frames(paths: list[Path]) -> Iterator[np.ndarray]:
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            return
        yield img
