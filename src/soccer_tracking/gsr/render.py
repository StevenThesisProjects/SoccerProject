"""Xem kết quả tracking bằng hình ảnh (video + ảnh quỹ đạo trên sân) cho pipeline SoccerNet-GSR.

    python -m soccer_tracking.gsr.render --data data/SoccerNetGS --split test --seq SNGS-116 \
        --tracker D_pitch_team_oc sort --out outputs/soccernet_test/gt_test

Đầu ra (trong <out>/videos/<tracker>/):
    <seq>.mp4        khung + ID trên ảnh gốc, minimap mặt sân góc dưới phải (vệt 2 s; chấm trắng = vị trí GT)
    <seq>_pitch.png  toàn bộ quỹ đạo của clip trên mặt sân (mỗi ID một màu)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..homography.pitch import Minimap
from . import DEFAULT_OUT
from .format import frame_images, load_labels, objects_df, sn_to_ours


def _color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(int(tid) * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def _poly(mm: Minimap, board: np.ndarray, xy: np.ndarray, color, thickness: int) -> None:
    """Vẽ quỹ đạo (mét) lên minimap bằng màu của ID."""
    if len(xy) > 1:
        cv2.polylines(board, [mm.to_px(xy).astype(np.int32).reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)


def _gt_pitch(labels: dict) -> dict[int, np.ndarray]:
    """frame_id -> (n, 2) vị trí chân GT trên sân (toạ độ dự án, mét)."""
    obj = objects_df(labels)
    obj = obj[(obj.role != "ball") & obj.x_bottom_middle.notna()]
    out = {}
    for f, g in obj.groupby("frame_id"):
        out[int(f)] = sn_to_ours(g[["x_bottom_middle", "y_bottom_middle"]].to_numpy(float))
    return out


def render_sequence(seq_dir: Path, tracks_csv: Path, out_dir: Path, title: str, max_frames: int | None = None,
                    show_gt: bool = True, scale: float = 6.0, trail_s: float = 2.0) -> tuple[Path, Path]:
    labels = load_labels(seq_dir / "Labels-GameState.json")
    info = labels.get("info", {})
    fps = float(info.get("frame_rate", 25))
    im_dir = seq_dir / info.get("im_dir", "img1")
    names = [im["file_name"] for im in frame_images(labels)]
    df = pd.read_csv(tracks_csv)
    groups = df.groupby("frame_id").indices
    gt = _gt_pitch(labels) if show_gt else {}
    n = len(names) if max_frames is None else min(len(names), max_frames)

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{seq_dir.name}.mp4"
    png = out_dir / f"{seq_dir.name}_pitch.png"
    mm = Minimap(scale=scale, margin=3)
    wr = None
    trail: dict[int, list] = {}
    full: dict[int, list] = {}
    for f in range(n):
        img = cv2.imread(str(im_dir / names[f]))
        if img is None:
            print(f"[render] không đọc được ảnh {im_dir / names[f]} - dừng ở frame {f}")
            break
        h, w = img.shape[:2]
        if wr is None:
            wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        board = mm.base()
        rows = df.iloc[groups.get(f, [])]
        for r in rows.itertuples(index=False):
            c = _color(r.track_id)
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
            cv2.putText(img, str(int(r.track_id)), (int(r.x1), max(14, int(r.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, c, 2, cv2.LINE_AA)
            if np.isfinite(r.X_m) and np.isfinite(r.Y_m):
                trail.setdefault(int(r.track_id), []).append((f, r.X_m, r.Y_m))
                full.setdefault(int(r.track_id), []).append((r.X_m, r.Y_m))
        if f in gt:                                       # vị trí GT: vòng tròn trắng
            for p in mm.to_px(gt[f]):
                cv2.circle(board, (int(p[0]), int(p[1])), 7, (255, 255, 255), 1, cv2.LINE_AA)
        for tid, pts in trail.items():
            pts[:] = [p for p in pts if f - p[0] < fps * trail_s]
            if pts and pts[-1][0] == f:
                xy = np.array([(p[1], p[2]) for p in pts])
                _poly(mm, board, xy, _color(tid), 2)
                p = mm.to_px(xy[-1:])[0]
                cv2.circle(board, (int(p[0]), int(p[1])), 4, _color(tid), -1, cv2.LINE_AA)
        bh, bw = board.shape[:2]
        img[h - bh - 10:h - 10, w - bw - 10:w - 10] = board
        cv2.putText(img, f"{title} | {seq_dir.name} | frame {f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        wr.write(img)
    if wr is not None:
        wr.release()

    big = Minimap(scale=10, margin=3)                      # ảnh quỹ đạo cả clip
    board = big.base()
    for t, p in full.items():
        _poly(big, board, np.array(p), _color(t), 2)
    cv2.putText(board, f"{title} | {seq_dir.name} | {len(full)} IDs", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(png), board)
    return mp4, png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="thư mục SoccerNetGS gốc")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seq", nargs="+", required=True, help="vd SNGS-116")
    ap.add_argument("--tracker", nargs="+", default=["D_pitch_team_oc"])
    ap.add_argument("--max-frames", type=int, default=None, help="chỉ vẽ N frame đầu (xem nhanh)")
    ap.add_argument("--no-gt", action="store_true", help="không vẽ vị trí GT trên minimap")
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    a = ap.parse_args(argv)
    for seq in a.seq:
        for trk in a.tracker:
            csv = a.out / "tracks" / trk / seq / "tracks.csv"
            if not csv.exists():
                print(f"[render] thiếu {csv} - bỏ qua")
                continue
            mp4, png = render_sequence(a.data / a.split / seq, csv, a.out / "videos" / trk, trk, a.max_frames,
                                       show_gt=not a.no_gt)
            print(f"[render] {mp4}\n[render] {png}")


if __name__ == "__main__":
    main()
