"""Đo thời gian từng khối trên máy hiện tại (Task 6.3): detect (các biến thể tối ưu), team, track, analytics.

    python -m soccer_tracking.profile --video data/videos/test_video.mp4 \
        --model data/models/gsr_yolo11m_1280.pt --frames 100

Mọi thứ ghi vào `outputs/profile_runs/` (xoá là sạch): profile.json + profile.md (thời gian, FPS);
KHÔNG đụng outputs/<clip>/.
Khối detect cần torch/ultralytics + best.pt; các khối còn lại dùng kết quả đã có của clip
(chạy `python -m soccer_tracking.pipeline` trước).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

DETECT_VARIANTS = {
    "baseline (v1: save_video, batch 1)": {"save_video": True, "batch": 1},
    "bỏ ghi video": {"save_video": False, "batch": 1},
    "+ batch 4": {"save_video": False, "batch": 4},
    "+ batch 8": {"save_video": False, "batch": 8},
    "+ imgsz 960": {"save_video": False, "batch": 8, "imgsz": 960},
    "+ imgsz 640": {"save_video": False, "batch": 8, "imgsz": 640},
    "half=false (đối chứng)": {"save_video": False, "batch": 8, "half": False},
}


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpu": platform.processor()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch"] = None
    return info


def profile_detect(video: Path, model: Path, out: Path, frames: int, variants: dict) -> list[dict]:
    from . import step1_detect
    rows = []
    for name, ov in variants.items():
        d = out / "detect" / "".join(c if c.isalnum() else "_" for c in name)
        argv = ["--model", str(model), "--video", str(video), "--outdir", str(d), "--max-frames", str(frames)]
        for k in ("imgsz", "batch"):
            if k in ov:
                argv += [f"--{k}", str(ov[k])]
        if ov.get("half") is False:
            argv.append("--no-half")
        if not ov.get("save_video", False):
            argv.append("--no-video")
        t0 = time.time()
        step1_detect.main(argv)
        wall = time.time() - t0
        meta = json.loads((d / "detections_v2.meta.json").read_text(encoding="utf-8"))
        tm = meta.get("timing") or {}
        n = meta.get("n_frames") or frames
        el = meta.get("elapsed_sec", wall)
        rows.append({"stage": "detect", "variant": name, "frames": n, "time_s": round(el, 2),
                     "fps": round(n / max(el, 1e-6), 2), "predict_s": tm.get("predict_s"),
                     "other_s": tm.get("other_s")})
        print(rows[-1])
    return rows


def profile_rest(video: Path, root: Path, out: Path, frames: int, tracker: str) -> list[dict]:
    import cv2

    from .analytics.run import load_cfg, run_analytics
    from .team.gsr import load_config
    from .team.run import classify_detections
    from .tracking.registry import load_tracker_config, resolve
    from .tracking.run import load_clip_inputs, run_one
    rows = []
    inp = load_clip_inputs(video, "dynamic", None, root)
    n = min(inp["n"], frames)
    dets = {f: v for f, v in inp["dets"].items() if f < n}
    cap = cv2.VideoCapture(str(video))
    t0 = time.time()
    k = 0
    while k < n and cap.read()[0]:
        k += 1
    t_dec = time.time() - t0
    rows.append({"stage": "decode video", "variant": "cv2.VideoCapture", "frames": n, "time_s": round(t_dec, 2),
                 "fps": round(n / t_dec, 1)})
    tm: dict = {}
    t0 = time.time()
    pred, team, _ = classify_detections(video, dets, load_config(None), 1, tm)
    dt = time.time() - t0
    rows.append({"stage": "team", "variant": "HSV hist + K-means (gồm decode)", "frames": n,
                 "time_s": round(dt, 2), "fps": round(n / dt, 1), **tm})
    tcfg = load_tracker_config(None)
    inp2 = {**inp, "dets": dets, "app": None, "team": team, "gt": None, "n": n,
            "H": None if inp["H"] is None else inp["H"][:n]}
    for src in ("class", "file"):
        df, info = run_one(inp2, tracker, resolve(tcfg, tracker), tcfg.get("common", {}), src)
        rows.append({"stage": "track", "variant": f"{tracker} team_source={src}", "frames": n,
                     "time_s": info["elapsed_sec"], "fps": info["fps_tracking"]})
        last = df
    csv = out / "tracks_profile.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    last.to_csv(csv, index=False)
    for vid in (False, True):
        t0 = time.time()
        s = run_analytics(csv, out / ("analytics_video" if vid else "analytics"), None, video, load_cfg(None),
                          make_video=vid, max_frames=n)
        dt = time.time() - t0
        rows.append({"stage": "analytics", "variant": "có video minimap" if vid else "không video", "frames": n,
                     "time_s": round(dt, 2), "fps": round(n / dt, 1), **s["timing_s"]})
    for r in rows[-8:]:
        print(r)
    return rows


def to_markdown(rows: list[dict], env: dict) -> str:
    lines = [f"Máy: {env.get('platform')} | python {env.get('python')} | torch {env.get('torch')} | "
             f"CUDA {env.get('cuda')} {env.get('gpu', '')}", "",
             "| Khối | Biến thể | Frames | Thời gian (s) | FPS | Chi tiết |", "|---|---|---|---|---|---|"]
    for r in rows:
        skip = ("stage", "variant", "frames", "time_s", "fps")
        extra = {k: v for k, v in r.items() if k not in skip and v is not None}
        lines.append(f"| {r['stage']} | {r['variant']} | {r['frames']} | {r['time_s']} | {r['fps']} | "
                     f"{', '.join(f'{k}={v}' for k, v in extra.items())} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đo thời gian từng khối của pipeline")
    ap.add_argument("--video", type=Path, default=Path("data/videos/test_video.mp4"))
    ap.add_argument("--model", type=Path, default=Path("data/models/gsr_yolo11m_1280.pt"))
    ap.add_argument("--root", type=Path, default=Path("outputs"), help="thư mục chứa outputs/<clip>/ đã có kết quả")
    ap.add_argument("--out", type=Path, default=Path("outputs/profile_runs"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--tracker", default="D_pitch_team_oc")
    ap.add_argument("--skip-detect", action="store_true", help="không đo detect (không có GPU/model)")
    ap.add_argument("--skip-rest", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if not a.skip_detect:
        rows += profile_detect(a.video, a.model, a.out, a.frames, DETECT_VARIANTS)
    if not a.skip_rest:
        rows += profile_rest(a.video, a.root, a.out, a.frames, a.tracker)
    env = env_info()
    (a.out / "profile.json").write_text(json.dumps({"env": env, "rows": rows}, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    md = to_markdown(rows, env)
    (a.out / "profile.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
