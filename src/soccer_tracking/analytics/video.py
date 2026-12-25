"""Video minimap overlay (Task 5.5): video gốc + khung + ID + đội + minimap góc phải dưới -> mp4 (demo).

Dùng lại bộ vẽ của team/render.py (khung màu theo đội, vệt 1.5 s trên minimap);
vị trí minimap lấy từ quỹ đạo đã làm mịn.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from ..team.render import render_video, video_frames


def overlay_tables(tracks: pd.DataFrame, traj: pd.DataFrame) -> pd.DataFrame:
    """Ghép đội + vị trí đã làm mịn từ traj vào tracks gốc (giữ nguyên khung); trả tracks_vis."""
    t = tracks.copy()
    key = traj[["frame", "player_id", "team", "X_m", "Y_m"]].rename(
        columns={"frame": "frame_id", "player_id": "track_id", "team": "_team", "X_m": "_X", "Y_m": "_Y"})
    t = t.merge(key, on=["frame_id", "track_id"], how="left")
    has = t._X.notna()
    t.loc[has, "X_m"], t.loc[has, "Y_m"] = t.loc[has, "_X"], t.loc[has, "_Y"]
    upd = has & (t.team_id != 2)                       # dòng class trọng tài giữ nguyên (track baseline có thể lẫn ID)
    t.loc[upd, "team_id"] = t.loc[upd, "_team"].astype(int)
    t = t.drop(columns=["_X", "_Y", "_team"])
    return t


def render_overlay(video: Path, tracks: pd.DataFrame, traj: pd.DataFrame, out_mp4: Path,
                   title: str = "", max_frames: int | None = None, max_width: int | None = 1280) -> Path:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if max_frames:
        n = min(n, max_frames)
    t = overlay_tables(tracks, traj)
    return render_video(video_frames(video), n, fps, t, out_mp4, title or f"{Path(video).stem} | analytics",
                        max_width=max_width)
