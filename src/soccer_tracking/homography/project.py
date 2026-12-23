"""Foot-point -> toạ độ mét (Task 2.5).

    from soccer_tracking.homography.project import pixel2meter, load_H_per_frame
    H = load_H_per_frame("outputs/clip01/homography/H_per_frame.npy")
    XY = pixel2meter([det.foot_point for det in dets], H[frame_id])

CLI: thêm X_m, Y_m, in_pitch cho toàn bộ detections + (tuỳ chọn) video kiểm tra có minimap
    python -m soccer_tracking.homography.project --video data/videos/clip01.mp4 --render
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .common import default_dir, load_config
from .geometry import pixel2meter
from .pitch import Minimap, PitchTemplate, draw_template_on_frame


def load_H_per_frame(path) -> np.ndarray:
    return np.load(path)


def foot_points(df: pd.DataFrame) -> np.ndarray:
    return np.c_[(df["x1"].to_numpy() + df["x2"].to_numpy()) / 2.0, df["y2"].to_numpy()]


def in_pitch(xy: np.ndarray, pitch: PitchTemplate, margin: float = 2.0) -> np.ndarray:
    """True nếu điểm nằm trong sân (cho phép lệch `margin` m) - thay cho ROI polygon pixel cũ."""
    ok = np.all(np.isfinite(xy), axis=1)
    out = np.zeros(len(xy), bool)
    out[ok] = pitch.contains(xy[ok], margin)
    return out


def add_pitch_coords(df: pd.DataFrame, H_per_frame: np.ndarray, pitch: PitchTemplate | None = None,
                     margin: float = 2.0) -> pd.DataFrame:
    """Thêm cột u, v (foot point), X_m, Y_m, in_pitch cho bảng detections (schema 2.0)."""
    pitch = pitch or PitchTemplate()
    df = df.copy()
    uv = foot_points(df)
    XY = np.full_like(uv, np.nan)
    for fid, idx in df.groupby("frame_id").indices.items():
        if fid < len(H_per_frame):
            XY[idx] = pixel2meter(uv[idx], H_per_frame[fid])
    df["u"], df["v"] = uv[:, 0].astype(np.float32), uv[:, 1].astype(np.float32)
    df["X_m"], df["Y_m"] = XY[:, 0].astype(np.float32), XY[:, 1].astype(np.float32)
    df["in_pitch"] = in_pitch(XY, pitch, margin)
    return df


def render_check_video(video: Path, df: pd.DataFrame, H_per_frame: np.ndarray, pitch: PitchTemplate,
                       out_path: Path, info: list[dict] | None = None, mm_scale: float = 6.0) -> Path:
    """Video kiểm tra: vạch sân chiếu theo H_t (tím) + foot point + minimap góc dưới-phải."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    mm = Minimap(pitch, scale=mm_scale, margin=3)
    groups = df.groupby("frame_id").indices
    cls_col = {"ball": (0, 255, 255), "referee": (30, 30, 30), "goalkeeper": (0, 140, 255)}
    for t in tqdm(range(len(H_per_frame)), desc="render", unit="frame"):
        ok, f = cap.read()
        if not ok:
            break
        Ht = H_per_frame[t]
        good = np.all(np.isfinite(Ht))
        img = draw_template_on_frame(f, Ht, pitch, (255, 0, 255), 2) if good else f.copy()
        board = mm.base()
        idx = groups.get(t, [])
        if len(idx):
            d = df.iloc[idx]
            for _, r in d.iterrows():
                c = cls_col.get(r.class_name, (255, 255, 255))
                cv2.circle(img, (int(r.u), int(r.v)), 5, c if r.in_pitch else (0, 0, 255), -1)
            dd = d[d.in_pitch & (d.conf >= 0.3)]
            for _, r in dd.iterrows():
                p = mm.to_px([(r.X_m, r.Y_m)])[0]
                cv2.circle(board, (int(p[0]), int(p[1])), 5, cls_col.get(r.class_name, (255, 255, 255)), -1,
                           cv2.LINE_AA)
        if good:  # vùng camera đang nhìn trên minimap
            corners = pixel2meter(np.array([[0, h], [w, h], [w, h * 0.3], [0, h * 0.3]], float), Ht)
            if np.all(np.isfinite(corners)):
                cv2.polylines(board, [np.int32(mm.to_px(corners))], True, (0, 255, 255), 1, cv2.LINE_AA)
        bh, bw = board.shape[:2]
        img[h - bh - 10:h - 10, w - bw - 10:w - 10] = board
        st = (info[t].get("status") if info else "") or ""
        cv2.putText(img, f"frame {t} | H: {st if good else 'none'}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        wr.write(img)
    cap.release()
    wr.release()
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 2.5 - Foot-point -> toạ độ mét")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--detections", type=Path, default=None)
    ap.add_argument("--H", dest="H", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--render", action="store_true", help="Xuất video kiểm tra có minimap")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out_dir = a.outdir or default_dir(a.video)
    det = a.detections or Path("outputs") / a.video.stem / "step1" / "detections_v2.parquet"
    Hp = a.H or out_dir / "H_per_frame.npy"
    from ..io import load_detections
    df, meta = load_detections(det, as_dataframe=True)
    H = load_H_per_frame(Hp)
    p = cfg.get("pitch", {})
    pitch = PitchTemplate(p.get("length", 105.0), p.get("width", 68.0))
    df = add_pitch_coords(df, H, pitch, cfg.get("projection", {}).get("pitch_margin_m", 2.0))
    out = out_dir / "detections_pitch.parquet"
    df.to_parquet(out, index=False)
    has = df["X_m"].notna()
    print(f"✅ {out}: {len(df)} detections | có toạ độ: {has.mean():.1%} | "
          f"trong sân: {df['in_pitch'].mean():.1%} | ngoài sân (bị lọc): {(has & ~df['in_pitch']).sum()}")
    if a.render:
        import json
        info_p = Hp.with_suffix(".json")
        info = json.loads(info_p.read_text(encoding="utf-8"))["frames"] if info_p.exists() else None
        vp = render_check_video(a.video, df, H, pitch, out_dir / "homography_check.mp4", info)
        print(f"🎬 {vp}")


if __name__ == "__main__":
    main()
