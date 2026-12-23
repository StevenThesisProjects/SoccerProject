"""Homography động theo frame (Task 2.4).

    python -m soccer_tracking.homography.dynamic --video data/videos/clip01.mp4
        -> outputs/clip01/homography/H_per_frame.npy   (N, 3, 3), NaN = không có H
           outputs/clip01/homography/H_per_frame.json  (trạng thái từng frame + cấu hình)

Thuật toán (mỗi shot, mỗi anchor calibration):
  1. Lan truyền xuôi & ngược từ frame anchor tới nửa đường sang anchor kế bên / hết shot.
  2. M_t = chuyển động camera (frame t -> keyframe K), ước lượng bằng ORB+RANSAC / LK / ECC,
     đã che bbox cầu thủ + overlay tĩnh.   H_t = H_K · M_t.
     So với keyframe (không phải frame liền trước) để sai số KHÔNG cộng dồn mỗi frame; chỉ đổi keyframe
     khi số inlier với K tụt dưới `keyframe_min_inliers` (camera đã pan xa).
  3. Drift: mỗi `check_every` frame đo độ khớp vạch trắng (median px). Vượt `max_median_px` -> thử
     refine theo vạch; nếu khớp tốt -> tái neo tại frame đó (keyframe mới).
  4. Đổi shot -> reset hoàn toàn (mỗi shot dùng anchor riêng; shot không có anchor => NaN).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .common import default_dir, load_config
from .geometry import normalize_h
from .gmc import CameraMotion, build_mask, ground_mask
from .lines import LineMap, line_residual, refine_with_lines
from .pitch import PitchTemplate
from .shots import load_shots

STATUS_CODES = {"no_anchor": 0, "anchor": 1, "tracked": 2, "held": 3, "lost": 4, "reanchored": 5}


def _load_boxes(path: Path | None) -> dict[int, np.ndarray]:
    if path is None or not Path(path).exists():
        return {}
    from ..io import load_detections
    df, _ = load_detections(path, as_dataframe=True)
    return {int(f): g[["x1", "y1", "x2", "y2"]].to_numpy() for f, g in df.groupby("frame_id")}


class _CompactLines:
    """Lưu mask vạch gọn (uint8), tính distance transform khi cần."""

    def __init__(self, lm: LineMap):
        self.mask, self.field, self.scale = lm.mask, lm.field, lm.scale

    def get(self) -> LineMap:
        return LineMap(self.mask, self.field, cv2.distanceTransform(255 - self.mask, cv2.DIST_L2, 5), self.scale)


def propagate_shot(shot: dict, grays: dict, masks: dict, lines: dict, cm: CameraMotion, cfg: dict,
                   pitch: PitchTemplate, H_out: np.ndarray, info: list[dict]) -> None:
    gcfg, dcfg = cfg.get("gmc", {}), cfg.get("drift", {})
    kf_min = gcfg.get("keyframe_min_inliers", 250)
    max_hold = int(gcfg.get("max_hold_frames", 10))
    s, e = shot["start"], shot["end"]
    anchors = sorted(shot["anchors"], key=lambda a: a["frame"])
    if not anchors:
        return
    fr = [a["frame"] for a in anchors]
    bounds = [s] + [(fr[i] + fr[i + 1]) // 2 + 1 for i in range(len(fr) - 1)] + [e + 1]

    for i, an in enumerate(anchors):
        a, Ha = an["frame"], np.asarray(an["H"], float)
        H_out[a] = Ha
        info[a].update(status="anchor", keyframe=a)
        lo, hi = bounds[i], bounds[i + 1] - 1
        for seq in (range(a + 1, hi + 1), range(a - 1, lo - 1, -1)):
            K, HK, prev, fails = a, Ha, a, 0
            for t in seq:
                r = cm.estimate(grays[K], grays[t], masks[K], masks[t], ref_key=K, cur_key=t)
                if not r.ok and K != prev and np.all(np.isfinite(H_out[prev])):
                    K, HK = prev, H_out[prev]
                    r = cm.estimate(grays[K], grays[t], masks[K], masks[t], ref_key=K, cur_key=t)
                rec = info[t]
                rec.update(n_inliers=r.n_inliers, inlier_ratio=round(r.inlier_ratio, 3))
                if r.ok:
                    Ht, fails = normalize_h(HK @ r.M), 0
                    rec["status"] = "tracked"
                else:
                    fails += 1
                    Ht = H_out[prev].copy() if fails <= max_hold else np.full((3, 3), np.nan)
                    rec["status"] = "held" if fails <= max_hold else "lost"

                # drift check bằng vạch trắng
                if dcfg.get("enabled", True) and t in lines and np.all(np.isfinite(Ht)):
                    lm = lines[t].get()
                    res = line_residual(Ht, lm, pitch)
                    rec.update(line_median_px=res["median_px"], line_inlier_ratio=res["inlier_ratio"],
                               line_visible=res["n_visible"])
                    drift = (res["n_visible"] >= dcfg.get("min_visible", 150)
                             and np.isfinite(res["median_px"]) and res["median_px"] > dcfg.get("max_median_px", 4.0))
                    rec["drift"] = bool(drift)
                    if drift and dcfg.get("auto_reanchor", True):
                        H2, inf = refine_with_lines(Ht, lm, pitch)
                        if inf["ok"] and inf["after"]["median_px"] <= dcfg.get("reanchor_ok_px", 2.5):
                            Ht = H2
                            rec.update(status="reanchored", line_median_px=inf["after"]["median_px"])
                            K, HK = t, Ht

                H_out[t] = Ht
                rec["keyframe"] = int(K)
                if np.all(np.isfinite(Ht)):
                    prev = t
                    if r.ok and r.n_inliers < kf_min and rec["status"] != "reanchored":
                        K, HK = t, Ht   # overlap với keyframe cũ đã ít -> keyframe mới


def run(video: Path, shots_path: Path, cfg: dict, detections: Path | None = None) -> tuple[np.ndarray, list[dict]]:
    shots = load_shots(shots_path)
    pitch = PitchTemplate(shots["pitch"]["length"], shots["pitch"]["width"])
    gcfg, dcfg = cfg.get("gmc", {}), cfg.get("drift", {})
    cm = CameraMotion(gcfg.get("method", "orb"), gcfg.get("scale", 0.5), gcfg.get("n_features", 3000),
                      gcfg.get("ransac_px", 2.0), gcfg.get("min_inliers", 40))
    boxes = _load_boxes(detections)
    if not boxes:
        print("⚠️  Không có detections -> không che được cầu thủ (ước lượng chuyển động kém hơn)")
    overlay = gcfg.get("overlay_rects") or None
    check_every = int(dcfg.get("check_every", 5))

    cap = cv2.VideoCapture(str(video))
    n = int(shots["n_frames"])
    H_out = np.full((n, 3, 3), np.nan)
    info = [{"frame": i, "shot_id": None, "status": "no_anchor"} for i in range(n)]
    pbar = tqdm(total=n, desc="H per frame", unit="frame")
    for shot in shots["shots"]:
        s, e = shot["start"], shot["end"]
        for i in range(s, e + 1):
            info[i]["shot_id"] = shot["shot_id"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        grays, masks, lines = {}, {}, {}
        for t in range(s, e + 1):
            ok, f = cap.read()
            if not ok:
                break
            grays[t] = cm.prepare(f)
            masks[t] = build_mask(f.shape[:2], boxes.get(t), overlay, gcfg.get("box_pad_px", 8), cm.scale)
            if gcfg.get("ground_only", False):
                masks[t] = cv2.bitwise_and(masks[t], ground_mask(f, cm.scale))
            if dcfg.get("enabled", True) and ((t - s) % check_every == 0) and shot["anchors"]:
                lines[t] = _CompactLines(LineMap.from_frame(f, dcfg.get("line_scale", 0.5), boxes.get(t)))
        if not shot["anchors"]:
            print(f"⚠️  shot {shot['shot_id']} ({s}–{e}) chưa có anchor -> H = NaN")
        else:
            propagate_shot(shot, grays, masks, lines, cm, cfg, pitch, H_out, info)
        pbar.update(e - s + 1)
    pbar.close()
    cap.release()
    for r in info:
        r["status_code"] = STATUS_CODES[r["status"]]
    return H_out, info


def save(H: np.ndarray, info: list[dict], out_dir: Path, meta: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_npy, p_json = out_dir / "H_per_frame.npy", out_dir / "H_per_frame.json"
    np.save(p_npy, H)

    def clean(v):
        if isinstance(v, float | np.floating):
            return None if not np.isfinite(v) else round(float(v), 4)
        if isinstance(v, np.integer):
            return int(v)
        return v
    frames = [{k: clean(v) for k, v in r.items()} for r in info]
    p_json.write_text(json.dumps({**meta, "frames": frames}, indent=1, ensure_ascii=False), encoding="utf-8")
    return p_npy, p_json


def summarize(info: list[dict]) -> dict:
    st = {}
    for r in info:
        st[r["status"]] = st.get(r["status"], 0) + 1
    med = [r["line_median_px"] for r in info if r.get("line_median_px") is not None
           and np.isfinite(r["line_median_px"])]
    return {"status_counts": st, "n_frames": len(info),
            "line_median_px_median": float(np.median(med)) if med else None,
            "line_median_px_p95": float(np.percentile(med, 95)) if med else None,
            "n_drift_flags": sum(bool(r.get("drift")) for r in info)}


def _write_gate(H: np.ndarray, video: Path, detections: Path | None, cfg: dict, out_dir: Path) -> dict:
    """Cổng chất lượng H (Task 2.7): hình học + độ khớp vạch -> `H_gate.npz`; trả thống kê."""
    from .quality import gate_from_cfg, gate_sequence, measure_lines, save_gate
    gc = gate_from_cfg(cfg)
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    boxes = _load_boxes(detections)

    def get_frame(t: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, f = cap.read()
        return f if ok else None
    line_m = measure_lines(H, get_frame, gc, boxes)
    cap.release()
    gate = gate_sequence(H, size, line_m, gc)
    save_gate(out_dir / "H_gate.npz", gate)
    return gate.summary()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 2.4 - Homography động theo frame")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--shots", type=Path, default=None)
    ap.add_argument("--detections", type=Path, default=None,
                    help="Mặc định outputs/<clip>/step1/detections_v2.parquet")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--method", choices=["orb", "sift", "lk", "ecc"], default=None)
    ap.add_argument("--no-drift", action="store_true", help="Tắt kiểm tra/tái neo theo vạch trắng")
    ap.add_argument("--no-gate", action="store_true", help="Không tính cổng chất lượng H (H_gate.npz)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.method:
        cfg.setdefault("gmc", {})["method"] = a.method
    if a.no_drift:
        cfg.setdefault("drift", {})["enabled"] = False
    out_dir = a.outdir or default_dir(a.video)
    shots_path = a.shots or out_dir / "H_shots.json"
    det = a.detections or Path("outputs") / a.video.stem / "step1" / "detections_v2.parquet"

    t0 = time.time()
    H, info = run(a.video, shots_path, cfg, det)
    summ = summarize(info)
    meta = {"schema_version": "1.0", "video": str(a.video), "shots": str(shots_path),
            "convention": "H[t]: image pixel -> pitch metres; NaN = unknown",
            "status_codes": STATUS_CODES, "config": {k: cfg.get(k) for k in ("gmc", "drift")},
            "summary": summ, "elapsed_sec": round(time.time() - t0, 1)}
    if not a.no_gate and cfg.get("quality", {}).get("enabled", True):
        meta["gate"] = _write_gate(H, video=a.video, detections=det, cfg=cfg, out_dir=out_dir)
    p_npy, p_json = save(H, info, out_dir, meta)
    print(f"✅ {p_npy}\n✅ {p_json}")
    print(f"   {summ}")


if __name__ == "__main__":
    main()
