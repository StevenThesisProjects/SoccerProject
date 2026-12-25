"""Đánh giá Homography (Task 2.6).

    # 1) gán nhãn landmark thủ công (KHÔNG hiện overlay H để tránh thiên lệch), các frame cách đều
    python -m soccer_tracking.homography.evaluate annotate --video data/videos/clip01.mp4 --n-frames 8
    # 2) đo reprojection error + vẽ lỗi theo thời gian
    python -m soccer_tracking.homography.evaluate run --video data/videos/clip01.mp4

File nhãn: outputs/<clip>/homography/landmarks_gt.json
    [{"frame": 0, "name": "half_top", "u": 428.1, "v": 325.4, "annotator": "M5"}, ...]
Mục tiêu kế hoạch: >= 20 điểm, trải đều theo thời gian và không gian.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import default_dir, load_config, read_frame, video_meta
from .geometry import meter2pixel, pixel2meter
from .pitch import PitchTemplate


def evaluate(gt: list[dict], H_per_frame: np.ndarray, pitch: PitchTemplate) -> pd.DataFrame:
    rows = []
    for g in gt:
        t = int(g["frame"])
        H = H_per_frame[t] if t < len(H_per_frame) else np.full((3, 3), np.nan)
        XY = np.array(pitch.landmarks[g["name"]], float)
        uv = np.array([g["u"], g["v"]], float)
        XY_hat = pixel2meter(uv, H)[0]
        uv_hat = meter2pixel(XY, H)[0]
        rows.append({"frame": t, "name": g["name"], "u": uv[0], "v": uv[1], "X": XY[0], "Y": XY[1],
                     "X_hat": XY_hat[0], "Y_hat": XY_hat[1],
                     "err_m": float(np.linalg.norm(XY_hat - XY)), "err_px": float(np.linalg.norm(uv_hat - uv)),
                     "annotator": g.get("annotator", "")})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> dict:
    ok = df["err_m"].notna()
    e_m, e_px = df.loc[ok, "err_m"], df.loc[ok, "err_px"]
    if not ok.any():
        return {"n_points": int(len(df)), "n_with_H": 0}
    return {"n_points": int(len(df)), "n_frames": int(df.frame.nunique()), "n_with_H": int(ok.sum()),
            "mean_m": float(e_m.mean()), "median_m": float(e_m.median()), "rmse_m": float(np.sqrt((e_m**2).mean())),
            "p95_m": float(e_m.quantile(0.95)), "max_m": float(e_m.max()),
            "mean_px": float(e_px.mean()), "median_px": float(e_px.median()), "max_px": float(e_px.max())}


def plot(df: pd.DataFrame, frames_info: list[dict] | None, out: Path, fps: float = 25.0,
         title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ax = 3 if frames_info else 2
    fig, axes = plt.subplots(n_ax, 1, figsize=(10, 2.6 * n_ax + 0.6), sharex=True)
    ok = df["err_m"].notna()
    per_f = df[ok].groupby("frame")[["err_m", "err_px"]].agg(["mean", "max"])
    for ax, col, unit in ((axes[0], "err_m", "m"), (axes[1], "err_px", "px")):
        ax.scatter(df.loc[ok, "frame"] / fps, df.loc[ok, col], s=14, alpha=0.5, color="#4C78A8",
                   label="từng landmark")
        ax.plot(per_f.index / fps, per_f[(col, "mean")], "-o", color="#E45756", ms=4, label="TB mỗi frame")
        ax.set_ylabel(f"reprojection error ({unit})")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    if frames_info:
        t = np.array([r["frame"] for r in frames_info]) / fps
        med = np.array([np.nan if r.get("line_median_px") is None else r["line_median_px"] for r in frames_info])
        m = np.isfinite(med)
        axes[2].plot(t[m], med[m], ".", color="#54A24B", ms=4, label="line residual (median px, không cần nhãn)")
        ra = [r["frame"] / fps for r in frames_info if r.get("status") == "reanchored"]
        an = [r["frame"] / fps for r in frames_info if r.get("status") == "anchor"]
        for x in ra:
            axes[2].axvline(x, color="#F58518", lw=0.8, alpha=0.6)
        for x in an:
            axes[2].axvline(x, color="#000000", lw=1.0, ls="--", alpha=0.6)
        axes[2].set_ylabel("px")
        axes[2].grid(alpha=0.3)
        axes[2].legend(loc="upper left", fontsize=8,
                       title="đường đứt: anchor | cam: tự tái neo", title_fontsize=7)
    axes[-1].set_xlabel("thời gian (s)")
    fig.suptitle(title or "Sai số Homography theo thời gian")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# ═════════════════════════ CLI ═════════════════════════
def cmd_annotate(a, cfg):
    from .clicker import Clicker
    out = a.gt or default_dir(a.video) / "landmarks_gt.json"
    gt = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    _, n, _ = video_meta(a.video)
    frames = a.frames or [int(x) for x in np.linspace(0, n - 1, a.n_frames).round()]
    p = cfg.get("pitch", {})
    pitch = PitchTemplate(p.get("length", 105.0), p.get("width", 68.0))
    for t in frames:
        init = [g for g in gt if g["frame"] == t]
        pts = Clicker(read_frame(a.video, t), pitch, title=f"GT frame {t}", init_points=init,
                      show_overlay=False).run()
        if pts is None:
            print("Dừng (Esc). Đã lưu các frame trước đó.")
            break
        gt = [g for g in gt if g["frame"] != t] + [
            {"frame": t, "name": q["name"], "u": q["u"], "v": q["v"], "annotator": a.annotator} for q in pts]
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(gt, key=lambda g: (g["frame"], g["name"]))
        out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"   frame {t}: {len(pts)} điểm (tổng {len(gt)})")
    print(f"✅ {out}")


def cmd_run(a, cfg):
    d = default_dir(a.video)
    gt_p = a.gt or d / "landmarks_gt.json"
    H_p = a.H or d / "H_per_frame.npy"
    gt = json.loads(gt_p.read_text(encoding="utf-8"))
    H = np.load(H_p)
    p = cfg.get("pitch", {})
    pitch = PitchTemplate(p.get("length", 105.0), p.get("width", 68.0))
    df = evaluate(gt, H, pitch)
    info_p = H_p.with_suffix(".json")
    frames_info = json.loads(info_p.read_text(encoding="utf-8"))["frames"] if info_p.exists() else None
    _, _, fps = video_meta(a.video)
    out_dir = a.outdir or d / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "reprojection_errors.csv", index=False, float_format="%.4f")
    s = summary(df)
    if len(df) < 20:
        s["warning"] = f"Mới có {len(df)} điểm (< 20 theo kế hoạch)"
    (out_dir / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(df, frames_info, out_dir / "error_over_time.png", fps, f"{a.video.name} - sai số H")
    print(json.dumps(s, indent=2, ensure_ascii=False))
    print(f"✅ {out_dir}/reprojection_errors.csv, summary.json, error_over_time.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 2.6 - Đánh giá Homography")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("annotate", "run"):
        p = sub.add_parser(name)
        p.add_argument("--video", required=True, type=Path)
        p.add_argument("--gt", type=Path, default=None)
        p.add_argument("--config", type=Path, default=None)
        if name == "annotate":
            p.add_argument("--frames", type=int, nargs="*", default=None)
            p.add_argument("--n-frames", type=int, default=8)
            p.add_argument("--annotator", default="")
        else:
            p.add_argument("--H", dest="H", type=Path, default=None)
            p.add_argument("--outdir", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"annotate": cmd_annotate, "run": cmd_run}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
