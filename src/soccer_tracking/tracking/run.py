"""Chạy tracker -> tracks.csv / tracks_mot.txt / tracks.json (Task 3.2, 3.7).

    # clip của nhóm (đọc outputs/<clip>/step1 + homography)
    python -m soccer_tracking.tracking.run --video data/videos/test_video.mp4 \
        --tracker bytetrack sort B_pitch C_pitch_team D_pitch_team_oc --render
    # sequence có GT (mô phỏng / dataset công khai) + chấm điểm TrackEval
    python -m soccer_tracking.tracking.run --seq outputs/sim/val/sim_0100 --tracker D_pitch_team_oc --eval

Đầu ra: outputs/<clip>/tracks/<tracker>/{tracks.csv, tracks_mot.txt, tracks.json, meta.json[, metrics.json]}
ByteTrack còn được chép ra outputs/<clip>/tracks_baseline.csv (+ _mot.txt) để giao M4 (Task 3.2).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..io import save_tracks_csv, save_tracks_json, tracks_to_df, tracks_to_mot
from ..types import TEAM_REFEREE, TEAM_UNKNOWN
from .base import run_tracker
from .registry import build_tracker, load_tracker_config, resolve


# ───────────────────────── chuẩn bị input ─────────────────────────
def filter_classes(dets_by_frame, app_by_frame, team_by_frame, classes):
    if not classes:
        return dets_by_frame, app_by_frame, team_by_frame
    keep = set(classes)
    D, A, T = {}, ({} if app_by_frame is not None else None), ({} if team_by_frame is not None else None)
    for f, lst in dets_by_frame.items():
        idx = [i for i, d in enumerate(lst) if d.class_name in keep]
        D[f] = [lst[i] for i in idx]
        if A is not None:
            A[f] = app_by_frame[f][idx] if len(idx) else app_by_frame[f][:0]
        if T is not None:
            T[f] = [team_by_frame[f][i] for i in idx]
    return D, A, T


def make_teams(dets_by_frame, source: str, team_by_frame=None, noise: float = 0.0, seed: int = 0):
    """class: trọng tài=2, còn lại -1 | mock: tất cả 0 (kế hoạch 3.5) | file/oracle: từ team_by_frame."""
    if source == "none":
        return None
    rng = np.random.default_rng(seed)
    out = {}
    for f, lst in dets_by_frame.items():
        if source == "mock":
            out[f] = [0] * len(lst)
        elif source == "class":
            out[f] = [TEAM_REFEREE if d.class_name == "referee" else TEAM_UNKNOWN for d in lst]
        elif source in ("file", "oracle"):
            if team_by_frame is None:
                raise ValueError("team_source=file nhưng không có dữ liệu đội (det_team.npy)")
            t = list(team_by_frame[f])
            if noise > 0:   # giả lập team classifier sai `noise` tỉ lệ
                t = [(1 - x) if x in (0, 1) and rng.random() < noise else x for x in t]
            out[f] = t
        else:
            raise ValueError(source)
    return out


def fixed_H(shots_path: Path, n: int) -> np.ndarray:
    """H 'mock' (Task 3.4 bước 3): mỗi shot dùng H của anchor đầu tiên cho mọi frame."""
    from ..homography.shots import load_shots
    sh = load_shots(shots_path)
    H = np.full((n, 3, 3), np.nan)
    for s in sh["shots"]:
        if s["anchors"]:
            H[s["start"]:s["end"] + 1] = s["anchors"][0]["H"]
    return H


def proxy_stats(df: pd.DataFrame, n_frames: int, fps: float) -> dict:
    """Thống kê không cần GT (để so sơ bộ trên clip chưa có nhãn)."""
    if len(df) == 0:
        return {"n_ids": 0}
    L = df.groupby("track_id").size()
    per_frame = df.groupby("frame_id").size()
    return {"n_ids": int(L.size), "mean_track_len_frames": float(L.mean()),
            "median_track_len_frames": float(L.median()),
            "short_tracks_lt_1s": int((L < fps).sum()), "mean_tracks_per_frame": float(per_frame.mean()),
            "id_births_per_min": float(L.size / (n_frames / fps / 60))}


# ───────────────────────── render ─────────────────────────
def _color(tid: int):
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def render(video: Path, df: pd.DataFrame, out: Path, title: str = "") -> Path:
    from ..homography.pitch import Minimap
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    mm = Minimap(scale=5, margin=3)
    groups = df.groupby("frame_id").indices
    n = int(df.frame_id.max()) + 1 if len(df) else 0
    trail: dict[int, list] = {}
    for f in tqdm(range(n), desc="render", unit="frame"):
        ok, img = cap.read()
        if not ok:
            break
        board = mm.base()
        for i in groups.get(f, []):
            r = df.iloc[i]
            c = _color(int(r.track_id))
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
            cv2.putText(img, str(int(r.track_id)), (int(r.x1), int(r.y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2,
                        cv2.LINE_AA)
            if np.isfinite(r.X_m):
                trail.setdefault(int(r.track_id), []).append((f, r.X_m, r.Y_m))
        for tid, pts in trail.items():
            pts[:] = [p for p in pts if f - p[0] < fps * 2]
            if pts and pts[-1][0] == f:
                xy = np.array([(p[1], p[2]) for p in pts])
                mm.draw_trajectories(board, {tid: xy}, thickness=1)
                p = mm.to_px(xy[-1:])[0]
                cv2.circle(board, (int(p[0]), int(p[1])), 4, _color(tid), -1, cv2.LINE_AA)
        bh, bw = board.shape[:2]
        img[h - bh - 10:h - 10, w - bw - 10:w - 10] = board
        cv2.putText(img, f"{title} | frame {f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)
        wr.write(img)
    cap.release()
    wr.release()
    return out


# ───────────────────────── main ─────────────────────────
def apply_h_gate(H, gate_path: Path):
    """Đặt H = NaN ở frame bị cổng chất lượng loại (xem homography/quality.py). Không có file -> giữ nguyên."""
    if H is None:
        return H
    if not Path(gate_path).exists():
        print(f"⚠️  --h-gate nhưng chưa có {gate_path} -> dùng H nguyên")
        return H
    from ..homography.quality import apply_gate, load_gate
    g = load_gate(gate_path)
    n = min(len(g.valid), len(H))
    g.valid = g.valid[:n]
    return apply_gate(H[:n], g)


def load_clip_inputs(video: Path, h_mode: str, app_path: Path | None, root: Path | None = None, h_gate: bool = False):
    from ..appearance import unflatten
    from ..io import load_detections
    base = Path(root or "outputs") / video.stem
    dets, meta = load_detections(base / "step1" / "detections_v2.parquet")
    n = int(meta.get("n_frames", len(dets)))
    fps = float(meta.get("video_info", {}).get("fps", 25.0))
    H = None
    if h_mode == "dynamic":
        H = np.load(base / "homography" / "H_per_frame.npy")
        if h_gate:
            H = apply_h_gate(H, base / "homography" / "H_gate.npz")
    elif h_mode == "fixed":
        H = fixed_H(base / "homography" / "H_shots.json", n)
    app = None
    p = app_path or base / "appearance" / "appearance.npy"
    if p.exists():
        app = unflatten(np.load(p), dets)
    team = None
    tp = base / "team" / "det_team.npy"            # output team classifier của M3 (khi có)
    if tp.exists():
        T = np.load(tp)
        team, r = {}, 0
        for f in sorted(dets):
            team[f] = T[r:r + len(dets[f])].tolist()
            r += len(dets[f])
    gt = None
    gp = Path("data/gt") / video.stem / "gt.txt"
    if gp.exists():
        from ..datasets.seq import read_mot_gt
        gt = read_mot_gt(gp)
    return dict(dets=dets, n=n, fps=fps, H=H, app=app, team=team, gt=gt, out=base / "tracks",
                size=tuple(meta.get("video_info", {}).get(k, 0) for k in ("width", "height")))


def load_seq_inputs(seq_dir: Path, h_mode: str, h_gate: bool = False):
    from ..datasets.seq import load_seq
    s = load_seq(seq_dir)
    H = s.H if h_mode != "none" else None
    if h_gate and H is not None and h_mode == "dynamic":
        H = apply_h_gate(H, Path(seq_dir) / "H_gate.npz")
    if h_mode == "fixed" and s.H is not None:
        H = np.repeat(s.H[:1], s.n_frames, axis=0)
    return dict(dets=s.dets_by_frame, n=s.n_frames, fps=s.fps, H=H, app=s.app_by_frame, team=s.team_by_frame,
                gt=s.gt, out=Path(seq_dir) / "tracks", size=(s.info.get("width", 1920), s.info.get("height", 1080)),
                reid=s.reid_by_frame)


def with_reid(app_by_frame, reid_by_frame, dets_by_frame, hist_dim: int = 48):
    """Ghép [histogram màu | ReID] cho GNN tracker. Thiếu histogram -> histogram đều."""
    if reid_by_frame is None:
        return app_by_frame
    out = {}
    for f, lst in dets_by_frame.items():
        n = len(lst)
        h = app_by_frame[f] if app_by_frame is not None and f in app_by_frame else np.full((n, hist_dim), 1 / hist_dim)
        r = reid_by_frame.get(f, np.zeros((n, 0)))
        out[f] = np.concatenate([np.asarray(h, np.float32).reshape(n, -1), np.asarray(r, np.float32).reshape(n, -1)], 1)
    return out


def run_one(inp: dict, name: str, spec: dict, common: dict, team_source: str, team_noise: float = 0.0,
            use_app: bool = True) -> tuple[pd.DataFrame, dict]:
    app_in = inp["app"]
    if (spec.get("type") == "gnn" or spec.get("use_reid")) and inp.get("reid") is not None:
        app_in = with_reid(app_in, inp["reid"], inp["dets"])
    dets, app, team = filter_classes(inp["dets"], app_in, inp["team"], common.get("classes"))
    teams = make_teams(dets, team_source, team, team_noise)
    tracker = build_tracker(spec, inp["fps"])
    t0 = time.time()
    tracks = run_tracker(tracker, dets, inp["H"], teams, app if use_app else None, n_frames=inp["n"])
    el = time.time() - t0
    df = tracks_to_df(tracks)
    info = {"tracker": name, "spec": spec, "team_source": team_source, "elapsed_sec": round(el, 2),
            "fps_tracking": round(inp["n"] / max(el, 1e-6), 1), "proxy": proxy_stats(df, inp["n"], inp["fps"])}
    if inp["gt"] is not None:
        from ..eval.mot import evaluate_tracks
        info["metrics"] = evaluate_tracks(inp["gt"], df, inp["n"], *inp["size"])
    return df, info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 3.x - chạy tracker, xuất tracks chuẩn")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--seq", type=Path)
    ap.add_argument("--tracker", nargs="+", default=None, help="Tên trong configs/tracker.yaml")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--H-mode", dest="h_mode", choices=["dynamic", "fixed", "none"], default="dynamic")
    ap.add_argument("--team-source", default=None, choices=["class", "mock", "file", "none"])
    ap.add_argument("--h-gate", action="store_true",
                    help="bỏ H ở frame không đạt cổng chất lượng (H_gate.npz) -> tracker lùi về IoU pixel")
    ap.add_argument("--appearance", type=Path, default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=None, help="thư mục gốc chứa <clip>/ (mặc định outputs)")
    a = ap.parse_args(argv)

    cfg = load_tracker_config(a.config)
    common = cfg.get("common", {})
    names = a.tracker or [cfg.get("default", "D_pitch_team_oc")]
    inp = (load_clip_inputs(a.video, a.h_mode, a.appearance, a.out_root, a.h_gate) if a.video
           else load_seq_inputs(a.seq, a.h_mode, a.h_gate))
    team_source = a.team_source or common.get("team_source", "class")
    if team_source == "file" and inp["team"] is None:
        print("⚠️  Chưa có det_team.npy -> dùng team_source=class")
        team_source = "class"
    out_root = a.outdir or inp["out"]
    summ_path = out_root / "summary.json"
    # gộp với kết quả các lần chạy trước (mỗi lần chỉ chạy vài tracker) thay vì ghi đè
    summary = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    for name in names:
        spec = resolve(cfg, name)
        df, info = run_one(inp, name, spec, common, team_source)
        od = out_root / name
        od.mkdir(parents=True, exist_ok=True)
        save_tracks_csv(df, od / "tracks.csv")
        tracks_to_mot(od / "tracks.csv", od / "tracks_mot.txt")
        save_tracks_json(df, od / "tracks.json", {"tracker": name}, inp["fps"])
        info.update(h_mode=a.h_mode, n_frames=inp["n"])
        (od / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        if spec.get("type") == "bytetrack" and a.video:
            shutil.copy(od / "tracks.csv", out_root.parent / "tracks_baseline.csv")
            shutil.copy(od / "tracks_mot.txt", out_root.parent / "tracks_baseline_mot.txt")
        msg = f"✅ {name:18s} {info['proxy']} | {info['fps_tracking']} fps"
        if "metrics" in info:
            m = info["metrics"]
            msg += " | " + " ".join(f"{k}={m[k]:.1f}" for k in ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "Frag"))
        print(msg)
        summary[name] = info
        if a.render and a.video:
            render(a.video, df, od / "tracks.mp4", name)
    out_root.mkdir(parents=True, exist_ok=True)
    summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
