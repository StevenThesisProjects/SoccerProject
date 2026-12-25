"""H tự động cho một video, không click tay: NBJW mỗi `every` frame + GMC -> H_per_frame.npy.

    python -m soccer_tracking.homography.auto --video data/videos/test_video.mp4 \\
        --nbjw-repo third_party/nbjw --kp data/models/nbjw/SV_kp_ft --lines data/models/nbjw/SV_lines_ft
    đọc : outputs/<clip>/step1/detections_v2.parquet (che cầu thủ khi tính GMC)
    ghi : outputs/<clip>/homography/H_per_frame.npy  (N, 3, 3) ảnh -> sân (mét), NaN = không có H
          outputs/<clip>/homography/H_auto.json      nguồn H và số neo NBJW từng frame, log NBJW, các shot

Đọc video một lượt, chỉ giữ keyframe của GMC trong RAM. Cách ghép: `nbjw.fuse`.
Cài NBJW: docs/reference/homography.md, mục 5.1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .common import default_dir, load_config, video_meta
from .dynamic import _load_boxes
from .gmc import CameraMotion, build_mask, ground_mask
from .nbjw import NBJW, NBJW_COMMIT, fuse

SRC_NAMES = {0: "không có H", 1: "ghép NBJW + GMC", 2: "giữ H của neo gần nhất", 3: "GMC từ neo xa"}


class ForwardGMC:
    """GMC chạy tiến từng frame, cùng logic keyframe với `dynamic.propagate_shot`.

    `step` trả chuyển động ảnh t -> ảnh đầu shot (đầu shot = ma trận đơn vị), vì neo tuyệt đối do NBJW lo."""

    def __init__(self, gcfg: dict, ground_only: bool = True):
        g = gcfg or {}
        self.cm = CameraMotion(g.get("method", "lk"), g.get("scale", 0.5), g.get("n_features", 3000),
                               g.get("ransac_px", 2.0), g.get("min_inliers", 40))
        self.kf_min, self.max_hold = g.get("keyframe_min_inliers", 250), int(g.get("max_hold_frames", 10))
        self.pad, self.overlay = g.get("box_pad_px", 8), g.get("overlay_rects") or None
        self.ground_only = ground_only

    def step(self, t: int, frame: np.ndarray, boxes, new_shot: bool) -> np.ndarray:
        gray = self.cm.prepare(frame)
        mask = build_mask(frame.shape[:2], boxes, self.overlay, self.pad, self.cm.scale)
        if self.ground_only:
            mask = cv2.bitwise_and(mask, ground_mask(frame, self.cm.scale))
        if new_shot:
            self.key = self.last = (t, gray, mask, np.eye(3))
            self.fails = 0
            return np.eye(3)
        r = self.cm.estimate(self.key[1], gray, self.key[2], mask)
        if not r.ok and self.key[0] != self.last[0]:
            self.key = self.last
            r = self.cm.estimate(self.key[1], gray, self.key[2], mask)
        if r.ok:
            H, self.fails = self.key[3] @ r.M, 0
            H = H / H[2, 2]
        else:
            self.fails += 1
            H = self.last[3].copy() if self.fails <= self.max_hold else np.full((3, 3), np.nan)
        if np.all(np.isfinite(H)):
            self.last = (t, gray, mask, H)
            if r.ok and r.n_inliers < self.kf_min:
                self.key = self.last
        return H


def run(video: Path, calibrate, cfg: dict, boxes_by_frame: dict | None = None) -> tuple[np.ndarray, dict]:
    """`calibrate(frame) -> (H hoặc None, thông tin)`, thường là `NBJW(...).calibrate`. -> (H (n,3,3), info)."""
    ac, boxes_by_frame = cfg.get("auto", {}) or {}, boxes_by_frame or {}
    every, window, hold = int(ac.get("every", 5)), int(ac.get("window", 25)), int(ac.get("hold", 2))
    cut = (cfg.get("calibration", {}) or {}).get("shot_cut_thresh", 0.6)
    gmc = ForwardGMC(cfg.get("gmc", {}), bool(ac.get("ground_only", True)))
    (w, h), _, _ = video_meta(video)
    cap = cv2.VideoCapture(str(video))
    Hg, cuts, log, Hk, prev, t = [], [], [], {}, None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(f, None, fx=0.25, fy=0.25), cv2.COLOR_BGR2HSV)
        hist = cv2.normalize(cv2.calcHist([small], [0, 1], None, [30, 32], [0, 180, 0, 256]), None)
        new = prev is None or cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL) < cut
        prev = hist
        if new:
            cuts.append(t)
        Hg.append(gmc.step(t, f, boxes_by_frame.get(t), new))
        if t % every == 0:
            H, inf = calibrate(f)
            log.append({"frame": t, **inf})
            if H is not None:
                Hk[t] = H
        t += 1
    cap.release()
    if t == 0:
        raise RuntimeError(f"Không đọc được frame nào từ {video}")
    shot = np.searchsorted(cuts, np.arange(t), side="right") - 1
    H, src, cnt = fuse(t, Hk, np.array(Hg), shot, w, h, window, hold, return_counts=True)
    ends = [*cuts[1:], t]
    return H, {"n_frames": t, "nbjw_commit": NBJW_COMMIT, "every": every, "window": window, "hold": hold,
               "src_names": SRC_NAMES, "per_frame_src": src.tolist(), "per_frame_anchors": cnt.tolist(),
               "shots": [{"start": s, "end": e - 1} for s, e in zip(cuts, ends, strict=True)], "nbjw": log}


def main(argv=None):
    ap = argparse.ArgumentParser(description="H tự động: NBJW + GMC -> H_per_frame.npy")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--nbjw-repo", type=Path, default=Path("third_party/nbjw"))
    ap.add_argument("--kp", type=Path, default=Path("data/models/nbjw/SV_kp_ft"))
    ap.add_argument("--lines", type=Path, default=Path("data/models/nbjw/SV_lines_ft"))
    ap.add_argument("--detections", type=Path, default=None, help="Mặc định outputs/<clip>/step1/detections_v2.parquet")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    det = a.detections or Path("outputs") / a.video.stem / "step1" / "detections_v2.parquet"
    boxes = _load_boxes(det)
    if not boxes:
        print(f"⚠️  Không có {det}: GMC không che được cầu thủ")
    nb = NBJW(a.nbjw_repo, a.kp, a.lines, a.device)
    H, info = run(a.video, nb.calibrate, load_config(a.config), boxes)
    out = a.outdir or default_dir(a.video)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "H_per_frame.npy", H)
    (out / "H_auto.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    src = np.array(info["per_frame_src"])
    print(f"✅ {out / 'H_per_frame.npy'}")
    for k, name in SRC_NAMES.items():
        print(f"   {name}: {np.mean(src == k):.1%} frame")


if __name__ == "__main__":
    main()
