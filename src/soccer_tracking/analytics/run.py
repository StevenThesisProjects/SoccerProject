"""Chạy toàn bộ analytics (P5) cho một clip.

    python -m soccer_tracking.analytics.run --tracks outputs/test_video/tracks_baseline.csv \
        --team outputs/team_test/test_video/tracks_team.csv --video data/videos/test_video.mp4

Đầu ra mặc định `outputs/analytics_test/<clip>/` (xoá thư mục là sạch). MẶC ĐỊNH CHỈ XUẤT HEATMAP (+ summary.json):
    heatmap/*.jpg                team_A/B, all_players, players/player_xxx_*.jpg
    summary.json                 thống kê nhẹ (số cầu thủ, số heatmap, thời gian)
Các đầu ra khác tắt mặc định, bật bằng khoá `outputs:` trong configs/analytics.yaml:
    outputs.trajectories         trajectories.csv / .json  quỹ đạo chuẩn {player_id, team, frame, X_m, Y_m, ...}
    outputs.video                <clip>_minimap.mp4  video gốc + khung + ID + đội + minimap
`--tracks` mặc định là tracks_baseline.csv (dữ liệu tạm khi chưa có tracker cuối); đội lấy từ `--team` (P4) nếu có.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import pandas as pd
import yaml

from . import DEFAULT_OUT
from .heatmap import make_heatmaps
from .trajectory import TrajConfig, build_trajectories, save_trajectories
from .video import render_overlay


def load_cfg(path: Path | None) -> dict:
    p = Path(path) if path else Path("configs/analytics.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def run_analytics(tracks_csv: Path, out_dir: Path, team_csv: Path | None = None, video: Path | None = None,
                  cfg: dict | None = None, fps: float | None = None, make_video: bool | None = None,
                  max_frames: int | None = None) -> dict:
    cfg = cfg or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(tracks_csv)
    team = pd.read_csv(team_csv) if team_csv and Path(team_csv).exists() else None
    if fps is None:
        fps = cfg.get("fps")
    if fps is None and video and Path(video).exists():
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    fps = float(fps or 25.0)
    tcfg = TrajConfig(**{k: (tuple(v) if k == "classes" else v) for k, v in cfg.get("trajectory", {}).items()})
    hcfg = cfg.get("heatmap", {})
    vcfg = cfg.get("video", {})
    outs = {"heatmap": True, "trajectories": False, "video": False, **(cfg.get("outputs") or {})}
    timing = {}

    t0 = time.time()
    traj = build_trajectories(tracks, fps, team, tcfg)
    if outs["trajectories"]:
        save_trajectories(traj, out_dir, fps, meta={"source_tracks": str(tracks_csv), "config": asdict(tcfg)})
    timing["trajectory_s"] = time.time() - t0

    t0 = time.time()
    files = []
    if outs["heatmap"]:
        files = make_heatmaps(traj, fps, out_dir / "heatmap", cell=hcfg.get("cell", 0.5),
                              sigma_m=hcfg.get("sigma_m", 2.0), min_frames=hcfg.get("min_frames", 50),
                              per_player=hcfg.get("per_player", True))
    timing["heatmap_s"] = time.time() - t0

    mp4 = None
    do_video = outs["video"] if make_video is None else make_video
    if do_video and video and Path(video).exists():
        t0 = time.time()
        mp4 = render_overlay(Path(video), tracks, traj, out_dir / f"{Path(video).stem}_minimap.mp4",
                             max_frames=max_frames or vcfg.get("max_frames"), max_width=vcfg.get("max_width", 1280))
        timing["video_s"] = time.time() - t0

    summary = {"tracks_csv": str(tracks_csv), "team_csv": str(team_csv) if team is not None else None, "fps": fps,
               "n_track_rows": int(len(tracks)), "n_players_kept": int(traj.player_id.nunique()),
               "frames": int(traj.frame.max() + 1) if len(traj) else 0,
               "interpolated_ratio": float(traj.is_interp.mean()) if len(traj) else 0.0,
               "outputs": {k: bool(v) for k, v in outs.items()},
               "players_with_team": {str(t): int(traj[traj.team == t].player_id.nunique()) for t in (0, 1, 2, -1)},
               "heatmaps": len(files), "video": str(mp4) if mp4 else None,
               "timing_s": {k: round(v, 2) for k, v in timing.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="P5 analytics: heatmap (tuỳ chọn: quỹ đạo, video minimap)")
    ap.add_argument("--tracks", required=True, help="tracks.csv (vd outputs/test_video/tracks_baseline.csv)")
    ap.add_argument("--team", default=None, help="tracks_team.csv từ P4 (ghi đè team_id)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--out", default=None, help=f"mặc định {DEFAULT_OUT}/<clip>")
    ap.add_argument("--video-out", action="store_true", help="xuất cả video minimap (mặc định chỉ heatmap)")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    clip = Path(a.video).stem if a.video else Path(a.tracks).parent.name
    out = Path(a.out) if a.out else Path(DEFAULT_OUT) / clip
    s = run_analytics(Path(a.tracks), out, Path(a.team) if a.team else None, Path(a.video) if a.video else None,
                      load_cfg(a.config), a.fps, True if a.video_out else None, a.max_frames)
    print(json.dumps(s, indent=2, ensure_ascii=False))
    print("->", out)


if __name__ == "__main__":
    main()
