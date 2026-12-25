"""Quỹ đạo cầu thủ trên sân (Task 5.1): schema chuẩn + làm mịn nhẹ + xuất CSV/JSON.

Schema (CSV, mỗi dòng 1 cầu thủ ở 1 frame; cột đầu là schema bắt buộc):

    player_id  int    id track (ổn định trong clip)
    team       int    0 / 1 hai đội, 2 trọng tài, -1 chưa biết  (hằng số theo track: vote đa số)
    frame      int    chỉ số frame (0-based)
    X_m, Y_m   float  vị trí chân trên sân sau làm mịn (mét; X dọc sân 0-105, Y ngang 0-68; gốc = góc cờ xa, trái)
    t_s        float  frame / fps
    X_raw, Y_raw float vị trí gốc từ tracker (sau khi bỏ điểm nhảy, nội suy khe)
    is_interp  int    1 nếu điểm do nội suy khe hở (không có quan sát)
    class_id   int    class detector (1 thủ môn, 2 cầu thủ, 3 trọng tài)

JSON: {"meta": {...}, "players": {"<id>": {"team", "class_id", "frames": [], "X_m": [], "Y_m": []}}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import signal as sg

SCHEMA = ["player_id", "team", "frame", "X_m", "Y_m"]
COLUMNS = SCHEMA + ["t_s", "X_raw", "Y_raw", "is_interp", "class_id"]


@dataclass
class TrajConfig:
    min_frames: int = 25          # bỏ track ngắn hơn (nhiễu / ID lẻ)
    max_gap: int = 12             # nội suy khe ≤ N frame (0.5 s ở 25 fps); khe dài hơn cắt thành 2 đoạn
    smooth_window: int = 7        # Savitzky-Golay làm mịn nhẹ (≈ 0.28 s)
    smooth_poly: int = 2
    jump_speed: float = 15.0      # m/s: điểm làm quãng đường nhảy vô lý (> ngưỡng) bị loại trước khi làm mịn
    keep_predicted: bool = True   # giữ điểm KF dự đoán (is_predicted=1) khi bị che khuất
    classes: tuple = (1, 2, 3)    # giữ thủ môn, cầu thủ, trọng tài


def track_team(team_ids: np.ndarray) -> int:
    """Vote đa số các đội đã biết (0/1/2); không có phiếu nào -> -1."""
    k = team_ids[team_ids >= 0]
    return int(np.bincount(k.astype(int)).argmax()) if len(k) else -1


def _drop_jumps(frames: np.ndarray, xy: np.ndarray, fps: float, vmax: float) -> np.ndarray:
    """Mask giữ điểm: loại điểm có tốc độ tức thời so với điểm giữ trước đó > vmax."""
    keep = np.ones(len(frames), bool)
    last = 0
    for k in range(1, len(frames)):
        dt = (frames[k] - frames[last]) / fps
        if dt > 0 and np.linalg.norm(xy[k] - xy[last]) / dt > vmax and (frames[k] - frames[last]) <= 50:
            keep[k] = False
        else:
            last = k
    return keep


def build_trajectories(tracks: pd.DataFrame, fps: float = 25.0, team: pd.DataFrame | None = None,
                       cfg: TrajConfig | None = None) -> pd.DataFrame:
    """tracks.csv (schema tracks) [+ bảng đội (frame_id, track_id, team_id) từ P4] -> bảng quỹ đạo."""
    cfg = cfg or TrajConfig()
    df = tracks.copy()
    if team is not None:
        t = team[["frame_id", "track_id", "team_id"]].rename(columns={"team_id": "team_new"})
        df = df.merge(t, on=["frame_id", "track_id"], how="left")
        df["team_id"] = df["team_new"].fillna(df["team_id"]).astype(int)
        df = df.drop(columns="team_new")
    df = df[df.class_id.isin(cfg.classes) & np.isfinite(df.X_m) & np.isfinite(df.Y_m)]
    if not cfg.keep_predicted and "is_predicted" in df:
        df = df[df.is_predicted == 0]
    rows = []
    for tid, g in df.sort_values("frame_id").groupby("track_id"):
        g = g.drop_duplicates("frame_id")
        if len(g) < cfg.min_frames:
            continue
        fr = g.frame_id.to_numpy(int)
        xy = g[["X_m", "Y_m"]].to_numpy(float)
        keep = _drop_jumps(fr, xy, fps, cfg.jump_speed)
        fr, xy, cls_ = fr[keep], xy[keep], g.class_id.to_numpy()[keep]
        tm = track_team(g.team_id.to_numpy()[keep])
        cls_id = int(np.bincount(cls_.astype(int)).argmax())
        ff, vv, interp, seg = sg.interp_gaps(fr, xy, cfg.max_gap)
        sm = vv.copy()
        for s in np.unique(seg):
            m = seg == s
            for c in (0, 1):
                sm[m, c] = sg.savgol(vv[m, c], cfg.smooth_window, cfg.smooth_poly)
        rows.append(pd.DataFrame({"player_id": int(tid), "team": tm, "frame": ff, "X_m": sm[:, 0], "Y_m": sm[:, 1],
                                  "t_s": ff / fps, "X_raw": vv[:, 0], "Y_raw": vv[:, 1],
                                  "is_interp": interp.astype(int), "class_id": cls_id, "_seg": seg}))
    if not rows:
        return pd.DataFrame(columns=COLUMNS + ["_seg"])
    out = pd.concat(rows, ignore_index=True).sort_values(["frame", "player_id"], kind="stable")
    return out.reset_index(drop=True)


def save_trajectories(traj: pd.DataFrame, out_dir: Path, fps: float, name: str = "trajectories",
                      meta: dict | None = None) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{name}.csv"
    traj[COLUMNS].to_csv(csv, index=False, float_format="%.3f")
    players = {}
    for pid, g in traj.groupby("player_id"):
        players[str(pid)] = {"team": int(g.team.iloc[0]), "class_id": int(g.class_id.iloc[0]),
                             "frames": g.frame.astype(int).tolist(), "X_m": np.round(g.X_m, 3).tolist(),
                             "Y_m": np.round(g.Y_m, 3).tolist()}
    js = out_dir / f"{name}.json"
    js.write_text(json.dumps({"meta": {"fps": fps, "pitch_m": [105.0, 68.0], "columns": SCHEMA,
                                       "team_codes": {"0": "đội A", "1": "đội B", "2": "trọng tài", "-1": "chưa biết"},
                                       "n_players": len(players), **(meta or {})}, "players": players},
                             ensure_ascii=False), encoding="utf-8")
    return csv, js
