"""Team classifier cho clip của nhóm (video + detections/tracks) - mọi output ra `outputs/team_test/<clip>/`.

A) Từ tracks có sẵn (CSV; mặc định tracks_baseline.csv - KHÔNG cần parquet/torch, chạy được ở mọi máy có OpenCV):
    python -m soccer_tracking.team.run tracks --video data/videos/test_video.mp4
   -> tracks_team_raw.csv (đội theo frame), tracks_team.csv (vote theo track), team_report.json,
      team_gallery.png (crop theo đội), <clip>_team.mp4 (khung màu theo đội + minimap)

B) Tích hợp vào tracker (cần detections_v2.parquet + pyarrow/scipy; trong .venv của dự án):
    python -m soccer_tracking.team.run track --video data/videos/test_video.mp4 --tracker D_pitch_team_oc
   -> det_team.npy + tracks/<tracker>_{no_team,team}/tracks.csv + video so sánh; KHÔNG ghi vào outputs/<clip>/team/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..types import TEAM_UNKNOWN
from . import DEFAULT_OUT
from . import features as ft
from .classifier import TeamClassifier
from .gsr import load_config
from .render import render_video, video_frames
from .smooth import switches_per_track, vote_by_track


def features_for_rows(video: Path, frame_ids: np.ndarray, boxes: np.ndarray, region: ft.Region,
                      want_crops: bool = False):
    """Đặc trưng màu cho từng dòng (frame, bbox). Đọc video 1 lượt."""
    F = np.zeros((len(frame_ids), ft.STATS_DIM), np.float32)
    crops: list = [None] * len(frame_ids) if want_crops else []
    by_f = pd.Series(np.arange(len(frame_ids))).groupby(frame_ids).apply(list).to_dict()
    last = max(by_f) if by_f else -1
    for f, img in enumerate(video_frames(video)):
        if f > last:
            break
        for i in by_f.get(f, []):
            F[i] = ft.crop_stats(img, boxes[i], region)
            if want_crops:
                x1, y1, x2, y2 = (int(max(0, v)) for v in boxes[i])
                c = img[y1:y2, x1:x2]
                crops[i] = cv2.resize(c, (48, 96)) if c.size else np.zeros((96, 48, 3), np.uint8)
    return (F, crops) if want_crops else F


def gallery(crops: list, teams: np.ndarray, path: Path, per_group: int = 40, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for t, name in ((0, "A"), (1, "B"), (2, "R"), (TEAM_UNKNOWN, "?")):
        idx = np.flatnonzero((teams == t) & np.array([c is not None for c in crops]))
        if not len(idx):
            continue
        pick = rng.choice(idx, min(per_group, len(idx)), replace=False)
        strip = np.concatenate([crops[i] for i in pick], axis=1)
        strip = np.pad(strip, ((0, 0), (0, max(0, 48 * per_group - strip.shape[1])), (0, 0)), constant_values=255)
        lab = np.full((18, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(lab, f"team {name}  (n={int((teams == t).sum())})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        rows += [lab, strip]
    if rows:
        cv2.imwrite(str(path), np.concatenate(rows, axis=0))


def cmd_tracks(a):
    video = Path(a.video)
    clip = video.stem
    out = Path(a.out) / clip
    out.mkdir(parents=True, exist_ok=True)
    tr_path = Path(a.tracks) if a.tracks else Path("outputs") / clip / "tracks_baseline.csv"
    df = pd.read_csv(tr_path)
    cfg = load_config(a.config)
    region = ft.REGIONS[cfg.region]
    boxes = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    F, crops = features_for_rows(video, df.frame_id.to_numpy(), boxes, region, want_crops=True)
    cls = df.class_id.to_numpy()
    clf = TeamClassifier(cfg).fit(F, cls)
    raw = clf.predict_features(F, cls).astype(np.int8)
    voted = vote_by_track(df.track_id.to_numpy(), raw)
    keep_ref = raw == 2
    voted[keep_ref] = 2
    d_raw, d_vote = df.copy(), df.copy()
    d_raw["team_id"], d_vote["team_id"] = raw, voted
    d_raw.to_csv(out / "tracks_team_raw.csv", index=False)
    d_vote.to_csv(out / "tracks_team.csv", index=False)
    (out / "team_classifier.json").write_text(clf.to_json(), encoding="utf-8")
    sw_raw = switches_per_track(df.track_id, df.frame_id, raw)
    sw_vote = switches_per_track(df.track_id, df.frame_id, voted)
    pl = cls == 2
    rep = {"clip": clip, "config": clf.to_json() and json.loads(clf.to_json())["cfg"], "fit": clf.fit_info_,
           "rows": int(len(df)), "players": int(pl.sum()),
           "unknown_ratio_players_raw": float((raw[pl] == TEAM_UNKNOWN).mean()),
           "unknown_ratio_players_voted": float((voted[pl] == TEAM_UNKNOWN).mean()),
           "team_share_players": {str(t): float((voted[pl] == t).mean()) for t in (0, 1)},
           "tracks": int(df.track_id.nunique()),
           "tracks_with_team_switch_raw": float((sw_raw.switches > 0).mean()) if len(sw_raw) else 0.0,
           "tracks_with_team_switch_voted": float((sw_vote.switches > 0).mean()) if len(sw_vote) else 0.0}
    (out / "team_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    gallery(crops, voted, out / "team_gallery.png")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not a.no_video:
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        n = min(n, a.max_frames) if a.max_frames else n
        mp4 = render_video(video_frames(video), n, fps, d_vote, out / f"{clip}_team.mp4", f"{clip} | team classifier")
        print("video ->", mp4)


def classify_detections(video: Path, dets: dict, cfg, fit_stride: int = 1, timing: dict | None = None):
    """Đội cho MỌI detection của clip: -> (pred int8 theo thứ tự dòng detections_v2, team_by_frame, classifier).

    Đặc trưng màu của từng bbox chỉ được tính một lần; K-means học trên toàn clip (không nhãn)."""
    import time
    t0 = time.time()
    region = ft.REGIONS[cfg.region]
    keys = [(f, i) for f in sorted(dets) for i in range(len(dets[f]))]
    boxes = np.array([dets[f][i].bbox for f, i in keys], float).reshape(-1, 4)
    frames = np.array([f for f, _ in keys])
    cls = np.array([dets[f][i].class_id for f, i in keys])
    F = features_for_rows(video, frames, boxes, region)
    t1 = time.time()
    fit = np.arange(len(F)) % max(1, fit_stride) == 0
    clf = TeamClassifier(cfg).fit(F[fit], cls[fit])
    t2 = time.time()
    pred = clf.predict_features(F, cls).astype(np.int8)
    if timing is not None:
        timing.update(features_s=round(t1 - t0, 3), fit_s=round(t2 - t1, 3), predict_s=round(time.time() - t2, 3),
                      n_boxes=len(keys))
    team = {f: [-1] * len(v) for f, v in dets.items()}
    for row, (f, i) in enumerate(keys):
        team[f][i] = int(pred[row])
    return pred, team, clf


def cmd_track(a):
    """Tích hợp vào tracker: Cost_team dùng đội dự đoán thay vì chỉ class trọng tài."""
    from ..io import save_tracks_csv
    from ..tracking.registry import load_tracker_config, resolve
    from ..tracking.run import load_clip_inputs, run_one
    video = Path(a.video)
    clip = video.stem
    out = Path(a.out) / clip
    inp = load_clip_inputs(video, a.h_mode, None)
    inp["team"] = None
    inp["gt"] = None
    pred, team, clf = classify_detections(video, inp["dets"], load_config(a.config))
    (out / "team").mkdir(parents=True, exist_ok=True)
    np.save(out / "team" / "det_team.npy", pred)
    tcfg = load_tracker_config(None)
    common = tcfg.get("common", {})
    for name in a.tracker:
        spec = resolve(tcfg, name)
        for tag, src, tb in (("no_team", "class", None), ("team", "file", team)):
            df, info = run_one({**inp, "team": tb}, name, spec, common, src)
            csv = out / "tracks" / f"{name}_{tag}" / "tracks.csv"
            save_tracks_csv(df, csv)
            n_sw = int((switches_per_track(df.track_id, df.frame_id, df.team_id).switches > 0).sum())
            print(f"{name:22s} {tag:8s} IDs={info['proxy'].get('n_ids')} tracks đổi đội={n_sw} "
                  f"fps={info['fps_tracking']}")
            if not a.no_video:
                cap = cv2.VideoCapture(str(video))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                n = min(n, a.max_frames) if a.max_frames else n
                render_video(video_frames(video), n, fps, df, out / "videos" / f"{clip}_{name}_{tag}.mp4",
                             f"{name} | {tag}")
    print("->", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Team classifier cho clip của nhóm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("tracks", "track"):
        p = sub.add_parser(n)
        p.add_argument("--video", required=True)
        p.add_argument("--config", default=None)
        p.add_argument("--out", default=DEFAULT_OUT)
        p.add_argument("--max-frames", type=int, default=None)
        p.add_argument("--no-video", action="store_true")
        if n == "tracks":
            p.add_argument("--tracks", default=None, help="mặc định outputs/<clip>/tracks_baseline.csv")
        else:
            p.add_argument("--tracker", nargs="+", default=["D_pitch_team_oc"])
            p.add_argument("--h-mode", default="dynamic", choices=["dynamic", "fixed", "none"])
    a = ap.parse_args(argv)
    {"tracks": cmd_tracks, "track": cmd_track}[a.cmd](a)


if __name__ == "__main__":
    main()
