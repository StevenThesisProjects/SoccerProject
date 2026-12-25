"""Heatmap vị trí (Task 5.2): histogram 2D + Gaussian (KDE) trên pitch template -> .jpg.

density():  đếm thời gian có mặt (giây) trên lưới `cell` m, làm mịn Gaussian σ = `sigma_m` mét
            (≈ KDE băng thông σ), chuẩn hoá max = 1
render():   phủ bản đồ màu lên sân (Minimap) - vùng gần 0 để trong suốt, vạch sân vẽ lại lên trên.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..homography.pitch import Minimap

PITCH = (105.0, 68.0)


def density(xy: np.ndarray, weights: np.ndarray | None = None, cell: float = 0.5, sigma_m: float = 2.0,
            pitch: tuple[float, float] = PITCH) -> np.ndarray:
    """xy (n, 2) mét -> mật độ (ny, nx) trong [0, 1]. Điểm ngoài sân (lệch ≤ 3 m) được kẹp vào biên."""
    nx, ny = int(round(pitch[0] / cell)), int(round(pitch[1] / cell))
    xy = np.asarray(xy, float)
    ok = np.isfinite(xy).all(axis=1)
    xy = np.clip(xy[ok], [0, 0], [pitch[0] - 1e-6, pitch[1] - 1e-6])
    w = None if weights is None else np.asarray(weights, float)[ok]
    H, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[ny, nx], range=[[0, pitch[1]], [0, pitch[0]]], weights=w)
    if sigma_m > 0:
        k = max(1, int(round(sigma_m / cell)))
        H = cv2.GaussianBlur(H, (0, 0), sigmaX=sigma_m / cell, sigmaY=sigma_m / cell,
                             borderType=cv2.BORDER_CONSTANT) if k else H
    m = H.max()
    return H / m if m > 0 else H


def render(dens: np.ndarray, title: str, mm: Minimap | None = None, alpha: float = 0.75, floor: float = 0.04,
           cmap: int = cv2.COLORMAP_INFERNO, footer: str = "") -> np.ndarray:
    mm = mm or Minimap(scale=10, margin=3)
    base = mm.base()
    h, w = base.shape[:2]
    x0, y0 = mm.to_px([(0, 0)])[0].astype(int)
    pw, ph = int(round(PITCH[0] * mm.scale)), int(round(PITCH[1] * mm.scale))
    d = cv2.resize(dens.astype(np.float32), (pw, ph), interpolation=cv2.INTER_CUBIC)
    d = np.clip(d, 0, 1)
    color = cv2.applyColorMap((d * 255).astype(np.uint8), cmap)
    a = np.clip((d - floor) / max(1e-6, 0.35 - floor), 0, 1) * alpha            # vùng thưa trong suốt
    canvas = base.copy()
    roi = canvas[y0:y0 + ph, x0:x0 + pw].astype(np.float32)
    mix = roi * (1 - a[..., None]) + color.astype(np.float32) * a[..., None]
    canvas[y0:y0 + ph, x0:x0 + pw] = mix.astype(np.uint8)
    lines = (base > 235).all(axis=2)                                             # vẽ lại vạch sân
    canvas[lines] = base[lines]
    cv2.rectangle(canvas, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if footer:
        cv2.putText(canvas, footer, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    bar = cv2.applyColorMap(np.tile(np.linspace(255, 0, 120, dtype=np.uint8)[:, None], (1, 12)), cmap)   # thang màu
    canvas[40:160, w - 26:w - 14] = bar
    cv2.putText(canvas, "max", (w - 48, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


TEAM_NAME = {0: "team A", 1: "team B", 2: "referee", -1: "unknown"}


def make_heatmaps(traj: pd.DataFrame, fps: float, out_dir: Path, cell: float = 0.5, sigma_m: float = 2.0,
                  min_frames: int = 50, per_player: bool = True, scale: float = 10.0) -> dict[str, Path]:
    """Xuất heatmap theo đội (0/1), tất cả cầu thủ, từng cầu thủ -> out_dir/*.jpg. Trả {tên: đường dẫn}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = Minimap(scale=scale, margin=3)
    dt = 1.0 / fps
    files: dict[str, Path] = {}

    def save(name: str, g: pd.DataFrame, title: str):
        d = density(g[["X_m", "Y_m"]].to_numpy(), np.full(len(g), dt), cell, sigma_m)
        img = render(d, title, mm, footer=f"{len(g)} frames ({len(g) * dt:.0f}s), sigma={sigma_m} m")
        p = out_dir / f"{name}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.save(out_dir / f"{name}.npy", d.astype(np.float32))
        files[name] = p

    field = traj[traj.team.isin([0, 1]) | (traj.class_id != 3)]
    if len(field):
        save("all_players", field, f"All players ({field.player_id.nunique()} tracks)")
    for t in (0, 1):
        g = traj[traj.team == t]
        if len(g):
            save(f"team_{'AB'[t]}", g, f"{TEAM_NAME[t]} ({g.player_id.nunique()} tracks)")
    if per_player:
        pdir = out_dir / "players"
        pdir.mkdir(exist_ok=True)
        for pid, g in traj.groupby("player_id"):
            if len(g) >= min_frames and (g.team.iloc[0] in (0, 1) or g.class_id.iloc[0] != 3):
                mm_name = f"players/player_{int(pid):03d}_{TEAM_NAME[int(g.team.iloc[0])].replace(' ', '')}"
                save(mm_name, g, f"Player {int(pid)} - {TEAM_NAME[int(g.team.iloc[0])]}")
    return files
