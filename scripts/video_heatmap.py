"""Chạy TOÀN BỘ pipeline trên 1 video thật (không cần nhãn) -> heatmap riêng từng cầu thủ (bỏ thủ môn, trọng tài).

    python scripts/video_heatmap.py --config ../videos/config.yaml --video ../videos/input/clip01.mp4
    python scripts/video_heatmap.py --config ../videos/config.yaml --all                 # mọi clip trong input_dir
    python scripts/video_heatmap.py --config ../videos/config.yaml --video ... --from track  # đổi tracker

Các bước (chi tiết: docs/pipeline/10_video_heatmap.md):
  1. scan   đọc video MỘT lượt: YOLO -> bbox; ReID + histogram áo từng bbox; cắt cảnh; GMC (chuyển động camera);
            NBJW mỗi 5 frame. Ghép NBJW + GMC -> H_per_frame. Ghi <out>/seq/ (cùng định dạng seq lúc chấm test).
  2. team   K-means màu áo -> đội của từng bbox (chỉ để tô màu / tách heatmap theo đội).
  3. track  tracker (gnn_reid | B_tuned) -> nối tracklet bằng ReID (0.6) -> nội suy khe <= 25 frame.
            Cùng cấu hình với số báo cáo (scripts/quick_valid.py).
  4. heat   giữ track có đa số là "player" và dài >= min_seconds -> heatmap từng cầu thủ + từng đội + tất cả.
Kết quả: <output_dir>/<clip>/heatmap/players/*.jpg, players.csv, report.md (thời gian từng bước, thống kê ID).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def _imwrite(path, img, params=None):
    """cv2.imwrite trên Windows không ghi được đường dẫn có dấu tiếng Việt (trả False, không báo lỗi)."""
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img, params or [])
    if ok:
        buf.tofile(str(path))
    return ok


def _imread(path, flags=cv2.IMREAD_COLOR):
    a = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(a, flags) if a.size else None


cv2.imwrite, cv2.imread = _imwrite, _imread      # áp cho cả analytics/heatmap.py (dùng chung module cv2)

STEPS = ["scan", "team", "track", "heat"]
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
CLASSES = ["player", "goalkeeper", "referee", "other"]          # như gsr/track.py (bóng không đưa vào tracker)


# ───────────────────────── cấu hình ─────────────────────────
def load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.resolve().parent

    def ab(p):
        return None if p in (None, "") else str((base / p).resolve()) if not Path(p).is_absolute() else str(p)
    cfg["input_dir"], cfg["output_dir"] = ab(cfg.get("input_dir", "input")), ab(cfg.get("output_dir", "output"))
    cfg["models"] = {k: ab(v) for k, v in (cfg.get("models") or {}).items()}
    for k in ("nbjw_kp", "nbjw_lines"):           # chưa tải bản fine-tune từ Kaggle -> dùng tạm trọng số gốc
        p = cfg["models"].get(k)
        if p and p.endswith("_ft") and not Path(p).exists() and Path(p[:-3]).exists():
            print(f"⚠️  thiếu {p} -> dùng trọng số NBJW gốc {Path(p[:-3]).name} (H kém hơn bản fine-tune)")
            cfg["models"][k] = p[:-3]
    for k in ("detect", "video", "homography", "team", "players", "outputs"):
        cfg[k] = cfg.get(k) or {}
    return cfg


def scan_key(cfg: dict) -> dict:
    """Phần cấu hình quyết định kết quả bước scan (đổi -> quét lại)."""
    m = cfg["models"]
    return {"models": {k: m.get(k) for k in ("detector", "reid", "nbjw_kp", "nbjw_lines")}, "detect": cfg["detect"],
            "video": cfg["video"], "homography": cfg["homography"]}


# ───────────────────────── 1. scan ─────────────────────────
class ForwardGMC:
    """GMC chạy tiến theo từng frame (không giữ cả shot trong RAM) - cùng logic keyframe với homography/dynamic.py.

    Hg[t] = chuyển động ảnh t -> ảnh đầu shot. Neo tuyệt đối do NBJW lo (nbjw.fuse), nên đầu shot lấy ma trận đơn vị."""

    def __init__(self, hcfg: dict, ground_only: bool):
        from soccer_tracking.homography.gmc import CameraMotion
        g = hcfg.get("gmc", {})
        self.cm = CameraMotion(g.get("method", "lk"), g.get("scale", 0.5), g.get("n_features", 3000),
                               g.get("ransac_px", 2.0), g.get("min_inliers", 40))
        self.kf_min, self.max_hold = g.get("keyframe_min_inliers", 250), int(g.get("max_hold_frames", 10))
        self.pad, self.overlay = g.get("box_pad_px", 8), g.get("overlay_rects") or None
        self.ground_only = ground_only

    def step(self, t: int, frame: np.ndarray, boxes: np.ndarray, new_shot: bool) -> np.ndarray:
        from soccer_tracking.homography.gmc import build_mask, ground_mask
        gray = self.cm.prepare(frame)
        mask = build_mask(frame.shape[:2], boxes, self.overlay, self.pad, self.cm.scale)
        if self.ground_only:
            mask = cv2.bitwise_and(mask, ground_mask(frame, self.cm.scale))
        if new_shot:
            self.K = self.last = (t, gray, mask, np.eye(3))
            self.fails = 0
            return np.eye(3)
        r = self.cm.estimate(self.K[1], gray, self.K[2], mask)
        if not r.ok and self.K[0] != self.last[0]:
            self.K = self.last
            r = self.cm.estimate(self.K[1], gray, self.K[2], mask)
        if r.ok:
            Ht, self.fails = self.K[3] @ r.M, 0
            Ht = Ht / Ht[2, 2]
        else:
            self.fails += 1
            Ht = self.last[3].copy() if self.fails <= self.max_hold else np.full((3, 3), np.nan)
        if np.all(np.isfinite(Ht)):
            self.last = (t, gray, mask, Ht)
            if r.ok and r.n_inliers < self.kf_min:          # ít điểm chung với keyframe -> keyframe mới
                self.K = self.last
        return Ht


def frames_of(video: Path, vcfg: dict):
    """Sinh (chỉ số frame đã lấy mẫu, frame BGR) + thông tin video sau lấy mẫu / thu nhỏ."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video {video}")
    fps0 = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tgt = float(vcfg.get("target_fps") or fps0)
    step = max(1, int(round(fps0 / tgt))) if fps0 > tgt * 1.4 else 1
    s = min(1.0, float(vcfg.get("max_height") or h0) / h0)
    size = (int(round(w0 * s / 2) * 2), int(round(h0 * s / 2) * 2))
    max_n = int(vcfg["max_seconds"] * fps0 / step) if vcfg.get("max_seconds") else None
    info = {"fps": fps0 / step, "fps_source": fps0, "frame_step": step, "width": size[0], "height": size[1],
            "source_size": [w0, h0], "frames_source": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}

    def gen():
        i = k = 0
        while True:
            ok, f = cap.read()
            if not ok or (max_n is not None and k >= max_n):
                break
            if i % step == 0:
                yield k, (f if s == 1.0 else cv2.resize(f, size, interpolation=cv2.INTER_AREA))
                k += 1
            i += 1
        cap.release()
    return gen(), info


def run_scan(video: Path, cfg: dict, seq_dir: Path, T: dict) -> dict:
    import torch
    from tqdm import tqdm
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    from soccer_tracking.appearance import DIM, torso_hist
    from soccer_tracking.datasets.seq import write_seq
    from soccer_tracking.homography.nbjw import NBJW, fuse
    from soccer_tracking.reid.model import crop, embed, load_reid
    from soccer_tracking.types import Detection

    LOGGER.setLevel("ERROR")                    # bỏ cảnh báo lặp mỗi frame ('half' is deprecated)
    m, d, hc = cfg["models"], cfg["detect"], cfg["homography"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("⚠️  Không có GPU: YOLO + ReID + NBJW trên CPU sẽ rất chậm (vài giây/frame)")
    half = bool(d.get("half", True)) and dev == "cuda"
    t0 = time.time()
    yolo = YOLO(m["detector"])
    names = dict(yolo.names)
    reid, _ = load_reid(m["reid"], dev)
    nb = NBJW(m["nbjw_repo"], m["nbjw_kp"], m["nbjw_lines"], dev)
    hcfg = yaml.safe_load((ROOT / "configs" / "homography.yaml").read_text(encoding="utf-8"))
    gmc = ForwardGMC(hcfg, bool(hc.get("ground_only", True)))
    cut_thresh = hcfg.get("calibration", {}).get("shot_cut_thresh", 0.6)
    every = int(hc.get("every", 5))
    T["load_models"] = time.time() - t0

    frames, vinfo = frames_of(video, cfg["video"])
    total = vinfo["frames_source"] // vinfo["frame_step"]
    if cfg["video"].get("max_seconds"):
        total = min(total, int(cfg["video"]["max_seconds"] * vinfo["fps"]))
    dets, Hg, cuts, kp_log, Hk = {}, [], [], [], {}
    E_parts, A_parts, buf, prev_hist = [], [], [], None

    def flush():
        if buf:
            E_parts.append(embed(reid, buf, dev, 256, half).astype(np.float16))
            buf.clear()

    for t, f in tqdm(frames, total=total, desc="scan", unit="frame"):
        a = time.time()
        r = yolo.predict(source=f, conf=d.get("conf", 0.1), iou=d.get("iou", 0.45), imgsz=d.get("imgsz", 1280),
                         device=dev, verbose=False, **({"half": True} if half else {}))[0]
        lst = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(float)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, f.shape[1])
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, f.shape[0])
            for b, c, k in zip(xyxy, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), strict=True):
                lst.append(Detection(t, tuple(map(float, b)), float(c), int(k), str(names[int(k)]), len(lst)))
        dets[t] = lst
        boxes = np.array([x.bbox for x in lst], float).reshape(-1, 4)
        b_ = time.time()
        T["detect"] += b_ - a

        buf.extend(crop(f, x.bbox) for x in lst)
        if len(buf) >= 512:
            flush()
        A_parts.append(np.array([torso_hist(f, x.bbox) for x in lst], np.float32).reshape(-1, DIM))
        c_ = time.time()
        T["reid_hist"] += c_ - b_

        small = cv2.resize(f, None, fx=0.25, fy=0.25)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        new_shot = prev_hist is None or cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < cut_thresh
        prev_hist = hist
        if new_shot:
            cuts.append(t)
        Hg.append(gmc.step(t, f, boxes, new_shot))
        e_ = time.time()
        T["gmc"] += e_ - c_

        if t % every == 0:
            H, inf = nb.calibrate(f)
            kp_log.append({"frame": t, **inf})
            if H is not None:
                Hk[t] = H
        T["nbjw"] += time.time() - e_
    a = time.time()
    flush()
    T["reid_hist"] += time.time() - a
    n = len(dets)
    if n == 0:
        raise RuntimeError(f"Không đọc được frame nào từ {video}")

    a = time.time()
    shot = np.zeros(n, int)
    for i, c in enumerate(cuts):
        shot[c:] = i
    Hf, src = fuse(n, Hk, np.array(Hg), shot, vinfo["width"], vinfo["height"], int(hc.get("window", 25)))
    T["fuse_h"] = time.time() - a

    info = {"fps": vinfo["fps"], "width": vinfo["width"], "height": vinfo["height"], "n_frames": n,
            "source": f"video {video.name}", "license": "video của nhóm", "split": "video", "det_source": "yolo",
            "h_mode": "nbjw+gmc", "video_info": vinfo}
    write_seq(seq_dir, video.stem, dets, info, None, Hf)
    E = np.concatenate(E_parts) if E_parts else np.zeros((0, reid.neck.num_features), np.float16)
    np.save(seq_dir / "reid.npy", E)
    np.save(seq_dir / "appearance.npy", np.concatenate(A_parts))
    ends = cuts[1:] + [n]
    (seq_dir / "H_info.json").write_text(json.dumps({"h_mode": "nbjw+gmc", "shots": [
        {"start": int(s), "end": int(e) - 1} for s, e in zip(cuts, ends, strict=True)]}, indent=1), encoding="utf-8")
    (seq_dir / "H_nbjw.json").write_text(json.dumps({"every": every, "per_frame_src": src.tolist(), "nbjw": kp_log}),
                                         encoding="utf-8")
    ok_kp = [r for r in kp_log if r["ok"]]
    return {"n_frames": n, "video": vinfo, "n_dets": int(sum(map(len, dets.values()))), "n_shots": len(cuts),
            "nbjw_frames": len(kp_log), "nbjw_ok": len(ok_kp) / max(1, len(kp_log)),
            "nbjw_rep_err_median": float(np.median([r["rep_err"] for r in ok_kp])) if ok_kp else None,
            "H_coverage": float(np.mean(src > 0)), "H_fused": float(np.mean(src == 1))}


# ───────────────────────── 2. team ─────────────────────────
def run_team(video: Path, cfg: dict, seq_dir: Path, vinfo: dict) -> dict:
    tc = cfg.get("team") or {}
    if tc.get("method", "color") == "color":
        return run_team_color(video, cfg, seq_dir)
    from soccer_tracking.datasets.seq import load_seq
    from soccer_tracking.team.gsr import load_config as load_team_cfg
    from soccer_tracking.team.run import classify_detections
    s = load_seq(seq_dir)
    if vinfo["frame_step"] != 1 or list(vinfo["source_size"]) != [vinfo["width"], vinfo["height"]] \
            or cfg["video"].get("max_seconds"):
        # video đã lấy mẫu / thu nhỏ: chỉ số frame và bbox không khớp video gốc -> phân đội từ histogram áo đã có
        from soccer_tracking.team.cluster import kmeans
        A = np.load(seq_dir / "appearance.npy")
        cls = np.array([x.class_name for f in sorted(s.dets_by_frame) for x in s.dets_by_frame[f]])
        pl = cls == "player"
        res = kmeans(A[pl][::max(1, int(tc.get("fit_stride", 5)))], 2)
        C = res[0] if isinstance(res, tuple) else res.centers
        pred = np.full(len(A), -1, np.int8)
        field = (cls == "player") | (cls == "goalkeeper")
        pred[field] = ((A[field][:, None] - C[None]) ** 2).sum(-1).argmin(1)
        pred[cls == "referee"] = 2
        np.save(seq_dir / "det_team.npy", pred)
        return {"method": "kmeans(appearance.npy)"}
    timing: dict = {}
    pred, _, _ = classify_detections(video, s.dets_by_frame, load_team_cfg(None), int(tc.get("fit_stride", 5)),
                                     timing)
    np.save(seq_dir / "det_team.npy", pred)
    return {"method": "team.run.classify_detections", **timing}


def run_team_color(video: Path, cfg: dict, seq_dir: Path) -> dict:
    """Đội 0/1 + "khác" (2: trọng tài, thủ môn) + không rõ (-1) theo màu Lab vùng thân (team/color_roles.py).

    Đọc lại video đúng như bước scan (cùng lấy mẫu / thu nhỏ). Ghi det_team.npy, det_color.npy và
    team_gallery.jpg (mỗi nhãn một hàng crop ngẫu nhiên, để kiểm tra bằng mắt)."""
    from soccer_tracking.datasets.seq import load_seq
    from soccer_tracking.team.color_roles import DIM, cluster_colors, torso_lab
    tc = cfg.get("team") or {}
    a = time.time()
    s = load_seq(seq_dir)
    keys = [(f, d) for f in sorted(s.dets_by_frame) for d in s.dets_by_frame[f]]
    by_f: dict = defaultdict(list)
    for i, (f, _) in enumerate(keys):
        by_f[f].append(i)
    rng = np.random.default_rng(0)
    sample = set(rng.choice(len(keys), min(len(keys), 3000), replace=False).tolist()) if keys else set()
    F = np.zeros((len(keys), DIM), np.float32)
    crops: dict = {}
    last = max(by_f) if by_f else -1
    frames, _ = frames_of(video, cfg["video"])
    for t, img in frames:
        if t > last:
            break
        for i in by_f.get(t, []):
            box = keys[i][1].bbox
            F[i] = torso_lab(img, box)
            if i in sample:
                x1, y1, x2, y2 = (int(max(0, v)) for v in box)
                c = img[y1:y2, x1:x2]
                if c.size:
                    crops[i] = cv2.resize(c, (48, 96))
    t_feat = time.time() - a
    cls = np.array([d.class_name for _, d in keys])
    conf = np.array([d.conf for _, d in keys], float)
    people = cls != "ball"
    lab, info = cluster_colors(F, people & (conf >= float(tc.get("fit_conf", 0.4))), int(tc.get("k", 6)),
                               int(tc.get("n_groups", 4)), float(tc.get("outlier", 2.0)))
    lab[~people] = -1
    np.save(seq_dir / "det_team.npy", lab)
    np.save(seq_dir / "det_color.npy", F)
    rows = []
    for t, name in ((0, "doi A"), (1, "doi B"), (2, "khac (trong tai / thu mon)"), (-1, "khong ro")):
        idx = [i for i in crops if lab[i] == t][:24]
        if not idx:
            continue
        strip = np.hstack([crops[i] for i in idx] + [np.zeros((96, 48, 3), np.uint8)] * (24 - len(idx)))
        bar = np.full((20, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{name}  ({(lab[people] == t).mean():.0%} box)", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        rows += [bar, strip]
    if rows:
        cv2.imwrite(str(seq_dir.parent / "team_gallery.jpg"), np.vstack(rows))
    if info.get("warning"):
        print("⚠️ ", info["warning"])
    return {"method": "color_lab", "features_s": round(t_feat, 2), **info}


# ───────────────────────── 3. track ─────────────────────────
def _box_overlap(B: np.ndarray):
    """-> (IoU, giao / diện tích box nhỏ hơn) giữa mọi cặp box."""
    x1, y1 = np.maximum(B[:, None, 0], B[None, :, 0]), np.maximum(B[:, None, 1], B[None, :, 1])
    x2, y2 = np.minimum(B[:, None, 2], B[None, :, 2]), np.minimum(B[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (ar[:, None] + ar[None] - inter + 1e-9), inter / (np.minimum(ar[:, None], ar[None]) + 1e-9)


def filter_dets(inp: dict, fc: dict) -> dict:
    """Lọc detection trước tracker (video thật khác SoccerNet):
    - trùng box khác class (YOLO hay ra cùng lúc player + referee/goalkeeper cho một người): giữ box conf cao nhất
    - chân nằm ngoài sân quá `off_pitch_m` mét (cầu thủ dự bị, ban huấn luyện, trọng tài biên)."""
    iou_t, ios_t = float(fc.get("dup_iou", 0.6)), float(fc.get("dup_ios", 0.85))
    m = fc.get("off_pitch_m", 2.0)
    stats = {"n_before": 0, "dup": 0, "off_pitch": 0}
    keys = [k for k in ("app", "team", "reid", "color", "cls0") if inp.get(k) is not None]
    for f, lst in inp["dets"].items():
        n = len(lst)
        stats["n_before"] += n
        if n == 0:
            continue
        keep = np.ones(n, bool)
        people = np.array([d.class_name != "ball" for d in lst])
        if fc.get("dedup", True) and people.sum() > 1:
            idx = np.where(people)[0]
            U, M = _box_overlap(np.array([lst[i].bbox for i in idx], float))
            for a in sorted(range(len(idx)), key=lambda k: -lst[idx[k]].conf):
                if not keep[idx[a]]:
                    continue
                dup = ((U[a] > iou_t) | (M[a] > ios_t)) & keep[idx]
                dup[a] = False
                keep[idx[dup]] = False
                stats["dup"] += int(dup.sum())
        H = inp["H"][f] if inp.get("H") is not None else None
        if m is not None and H is not None and np.all(np.isfinite(H)):
            for i, d in enumerate(lst):
                if keep[i] and people[i]:
                    q = H @ np.array([(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3], 1.0])
                    X, Y = q[:2] / q[2]
                    if not (-m <= X <= 105 + m and -m <= Y <= 68 + m):
                        keep[i] = False
                        stats["off_pitch"] += 1
        if keep.all():
            continue
        new = [d for d, k in zip(lst, keep, strict=True) if k]
        for j, d in enumerate(new):
            d.det_id = j
        inp["dets"][f] = new
        for k in keys:
            v = inp[k].get(f) if hasattr(inp[k], "get") else None
            if v is not None:
                inp[k][f] = [x for x, kk in zip(v, keep, strict=True) if kk] if isinstance(v, list) \
                    else np.asarray(v)[keep]
    stats["n_after"] = stats["n_before"] - stats["dup"] - stats["off_pitch"]
    return stats


def det_team_rows(df: pd.DataFrame, dets: dict, team: dict | None) -> np.ndarray:
    """Đội (det_team) của detection khớp với từng dòng track (IoU > 0.5), -1 nếu không khớp."""
    out = np.full(len(df), -1, int)
    if team is None:
        return out
    for f, g in df.groupby("frame_id"):
        lst = dets.get(int(f), [])
        if not lst:
            continue
        db = np.array([x.bbox for x in lst], float)
        M = _iou(g[["x1", "y1", "x2", "y2"]].to_numpy(float), db)
        j, ok = M.argmax(1), M.max(1) > 0.5
        out[g.index.to_numpy()[ok]] = np.asarray(team[int(f)])[j[ok]]
    return out


def split_by_team(df: pd.DataFrame, rows_team: np.ndarray, min_len: int = 25) -> tuple[pd.DataFrame, int]:
    """Cắt track khi đội (màu áo) đổi hẳn: ID đã nhảy sang cầu thủ đội kia. Đoạn đổi đội ngắn hơn `min_len` frame
    (che khuất, box dính hai người) coi là nhiễu, không cắt."""
    df = df.copy()
    df["_team"] = rows_team
    next_id, n_split = int(df.track_id.max()) + 1, 0
    for _, g in df.sort_values("frame_id").groupby("track_id"):
        t = g._team.to_numpy()
        known = np.isin(t, (0, 1))
        if known.sum() < 2 * min_len:
            continue
        lab = pd.Series(np.where(known, t, np.nan)).ffill().bfill().to_numpy().astype(int)
        runs = []                                   # [nhãn, đầu, cuối)
        for i, v in enumerate(lab):
            if runs and runs[-1][0] == v:
                runs[-1][2] = i + 1
            else:
                runs.append([v, i, i + 1])
        merged = []
        for r in runs:                              # đoạn ngắn nhập vào đoạn trước
            if merged and (r[2] - r[1] < min_len or merged[-1][0] == r[0]):
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        if len(merged) > 1 and merged[0][2] - merged[0][1] < min_len:
            merged[1][1] = 0
            merged = merged[1:]
        for r in merged[1:]:
            df.loc[g.index[r[1]:r[2]], "track_id"] = next_id
            next_id += 1
            n_split += 1
    return df.drop(columns="_team"), n_split


CLS_ID = {"goalkeeper": 1, "player": 2, "referee": 3}


def add_color_inputs(inp: dict, seq_dir: Path) -> None:
    """inp["color"]: màu Lab vùng áo từng box (det_color.npy của bước team), inp["cls0"]: class GỐC của detector
    (trước khi sửa theo màu). Gọi TRƯỚC filter_dets để hai mảng được lọc cùng box."""
    from soccer_tracking.datasets.seq import _per_frame, _rows_order
    p = Path(seq_dir) / "det_color.npy"
    inp["color"] = _per_frame(np.load(p), inp["dets"], _rows_order(inp["dets"])) if p.exists() else None
    inp["cls0"] = {f: [d.class_name for d in lst] for f, lst in inp["dets"].items()}


def match_rows(df: pd.DataFrame, dets: dict) -> np.ndarray:
    """Chỉ số detection (trong frame) khớp với từng dòng track (IoU > 0.5), -1 nếu không khớp."""
    out = np.full(len(df), -1, int)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for f, g in df.groupby("frame_id"):
        lst = dets.get(int(f), [])
        if not lst:
            continue
        M = _iou(g[["x1", "y1", "x2", "y2"]].to_numpy(float), np.array([x.bbox for x in lst], float))
        ok = M.max(1) > 0.5
        out[pos[g.index].to_numpy()[ok]] = M.argmax(1)[ok]
    return out


def _row_color(inp: dict, fr: np.ndarray, j: np.ndarray, tc: dict) -> np.ndarray:
    """Màu Lab vùng áo của detection khớp từng dòng; L nhân `l_weight` (mặc định 0.5) vì độ sáng đổi theo nắng /
    bóng râm trên sân, còn sắc độ (a, b) mới phân biệt áo."""
    col = np.array([inp["color"][f][jj][:3] if jj >= 0 else np.zeros(3) for f, jj in zip(fr, j, strict=True)], float)
    col[:, 0] *= float(tc.get("l_weight", 0.5))
    return col


def _wkmeans(X: np.ndarray, w: np.ndarray, k: int, seed: int = 0, it: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """K-means có trọng số (khởi tạo k-means++ theo trọng số), chạy 5 lần lấy tổng bình phương nhỏ nhất."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(5):
        C = [X[rng.choice(len(X), p=w / w.sum())]]
        for _ in range(1, k):
            d = np.min([((X - c) ** 2).sum(1) for c in C], axis=0) * w
            C.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        C = np.array(C, float)
        for _ in range(it):
            L = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C2 = np.array([np.average(X[L == c], axis=0, weights=w[L == c]) if (L == c).any() else C[c]
                           for c in range(k)])
            if np.allclose(C2, C):
                break
            C = C2
        L = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        sse = float((((X - C[L]) ** 2).sum(1) * w).sum())
        if best is None or sse < best[0]:
            best = (sse, C, L)
    return best[1], best[2]


def team_centers(df: pd.DataFrame, inp: dict, tc: dict) -> tuple[np.ndarray | None, dict]:
    """Màu hai đội học trên TRACKLET (như baseline SoccerNet-GSR: đặc trưng trung bình theo tracklet rồi K-means),
    không trên từng box: mỗi tracklet một điểm = trung vị màu áo các box tin cậy, trọng số = số box.
    K-means 2 cụm có trọng số (trọng tài, thủ môn ít box nên không kéo lệch tâm); đội 0 = áo tối hơn.
    Thang đo mỗi đội = trung vị (có trọng số) khoảng cách tracklet -> tâm, dùng để nhận ra trọng tài / thủ môn."""
    j = match_rows(df, inp["dets"])
    fr = df.frame_id.to_numpy(int)
    col = _row_color(inp, fr, j, tc)
    conf = np.array([inp["dets"][f][jj].conf if jj >= 0 else 0 for f, jj in zip(fr, j, strict=True)], float)
    good = (col[:, 0] > 0) & (conf >= float(tc.get("fit_conf", 0.4)))
    tids, X, W = [], [], []
    for tid, idx in df.groupby("track_id").indices.items():
        m = idx[good[idx]]
        if len(m) >= int(tc.get("tracklet_min_boxes", 10)):
            tids.append(tid)
            X.append(np.median(col[m], 0))
            W.append(len(m))
    if len(X) < 4:
        return None, {"error": f"quá ít tracklet để học màu ({len(X)})"}
    X, W = np.array(X), np.array(W, float)
    C, L = _wkmeans(X, W, 2)
    order = np.argsort(C[:, 0])                          # đội 0 = áo tối hơn (L thấp)
    C, L = C[order], np.argsort(order)[L]
    scale = []
    for c in (0, 1):
        d = np.linalg.norm(X[L == c] - C[c], axis=1)
        o = np.argsort(d)
        cw = np.cumsum(W[L == c][o])
        scale.append(max(6.0, float(d[o][np.searchsorted(cw, cw[-1] / 2)])))
    lw = float(tc.get("l_weight", 0.5))
    info = {"n_tracklets": len(X), "team_centers_lab": np.round(C * [1 / lw, 1, 1], 1).tolist(),
            "team_scale": np.round(scale, 1).tolist(),
            "team_box_share": [round(float(W[L == c].sum() / W.sum()), 3) for c in (0, 1)]}
    return C, {**info, "_col": col, "_good": good, "_j": j, "_scale": np.array(scale)}


def tracklet_labels(df: pd.DataFrame, inp: dict, centers: np.ndarray, scale: np.ndarray, tc: dict) -> tuple[
        pd.DataFrame, pd.DataFrame]:
    """Đội + vai trò cho TỪNG TRACKLET (bỏ phiếu trên cả đoạn, như baseline SoccerNet-GSR):
    d = khoảng cách màu trung vị tới tâm đội gần nhất, s = thang đo của đội đó:
    - d <= lo·s: cầu thủ của đội, kể cả khi detector gọi là referee (detector train trên SoccerNet hay gọi áo tối là
      trọng tài); thủ môn nếu detector đa số gọi goalkeeper
    - d >  hi·s: "khác" (trọng tài; thủ môn nếu detector đa số gọi goalkeeper)
    - ở giữa: theo phiếu detector (referee + goalkeeper >= 50 % -> "khác", ngược lại cầu thủ)
    - tracklet ngắn (< tracklet_min_boxes box có màu): vai trò theo phiếu detector, đội theo tâm gần nhất
    - không có box màu nào -> giữ nguyên (đa số class gốc, đội chưa biết).
    Ghi vào cột class_id / team_id của mọi dòng của tracklet; trả (df, bảng tracklet)."""
    j = match_rows(df, inp["dets"])
    fr = df.frame_id.to_numpy(int)
    col = _row_color(inp, fr, j, tc)
    conf = np.array([inp["dets"][f][jj].conf if jj >= 0 else 0 for f, jj in zip(fr, j, strict=True)], float)
    cls0 = np.array([inp["cls0"][f][jj] if jj >= 0 else "" for f, jj in zip(fr, j, strict=True)])
    good = (col[:, 0] > 0) & (conf >= float(tc.get("fit_conf", 0.4)))
    gk_min = float(tc.get("gk_vote", 0.5))
    lo, hi = float(tc.get("tracklet_lo", 1.5)), float(tc.get("tracklet_hi", 4.0))
    df = df.copy()
    rows = []
    for tid, idx in df.groupby("track_id").indices.items():
        c0 = pd.Series(cls0[idx][cls0[idx] != ""])
        vote = c0.value_counts(normalize=True)
        role0 = vote.idxmax() if len(vote) else "player"
        gk = float(vote.get("goalkeeper", 0)) >= gk_min
        m = idx[good[idx]]
        team, role, d = -1, role0, np.nan
        other = float(vote.get("referee", 0) + vote.get("goalkeeper", 0)) >= 0.5
        if len(m) >= 3:
            x = np.median(col[m], 0)
            dt = np.linalg.norm(centers - x, axis=1)
            t = int(dt.argmin())
            d = float(dt[t])
            if len(m) < int(tc.get("tracklet_min_boxes", 10)):      # đoạn ngắn: màu chưa tin được, theo detector
                team, role = (2, "goalkeeper" if gk else "referee") if other else (t, "player")
            elif d <= lo * scale[t] or (d <= hi * scale[t] and not other):
                team, role = t, ("goalkeeper" if gk else "player")
            else:
                team, role = 2, ("goalkeeper" if gk else "referee")
        df.iloc[idx, df.columns.get_loc("class_id")] = CLS_ID.get(role, 2)
        df.iloc[idx, df.columns.get_loc("team_id")] = team
        rows.append({"track_id": int(tid), "n": len(idx), "n_color": len(m), "role_detector": role0,
                     "vote_gk": round(float(vote.get("goalkeeper", 0)), 2),
                     "vote_ref": round(float(vote.get("referee", 0)), 2), "team": team, "role": role,
                     "dist_team": round(d, 1) if np.isfinite(d) else None})
    return df, pd.DataFrame(rows)


def box_team_nearest(df: pd.DataFrame, info: dict, centers: np.ndarray) -> np.ndarray:
    """Đội của từng dòng track theo tâm đội gần nhất (chỉ 0/1; -1 nếu box không có màu) - dùng để cắt track khi
    ID nhảy sang cầu thủ đội kia. Không có nhãn "khác", nên trọng tài / áo tối không làm nhãn nhấp nháy."""
    col, j = info["_col"], info["_j"]
    out = np.full(len(df), -1, int)
    ok = (j >= 0) & (col[:, 0] > 0)
    out[ok] = np.linalg.norm(col[ok][:, None] - centers[None], axis=2).argmin(1)
    return out


def run_track(cfg: dict, seq_dir: Path, out: Path) -> dict:
    from soccer_tracking.gsr.track import class_names
    from soccer_tracking.io import save_tracks_csv
    from soccer_tracking.team.color_roles import relabel_dets
    from soccer_tracking.tracking.merge import merge_tracks
    from soccer_tracking.tracking.postprocess import postprocess_tracks
    from soccer_tracking.tracking.registry import load_tracker_config, resolve
    from soccer_tracking.tracking.run import load_seq_inputs, proxy_stats, run_one
    tcfg = load_tracker_config(ROOT / "configs" / "tracker.yaml")
    name = cfg.get("tracker", "gnn_reid")
    spec = resolve(tcfg, name)
    if spec.get("type") == "gnn" and cfg["models"].get("gnn"):     # GNN chạy CPU như lúc chấm test (đồ thị nhỏ)
        spec["checkpoint"] = cfg["models"]["gnn"]
    inp = load_seq_inputs(seq_dir, "dynamic", False)
    fc = cfg.get("filter") or {}
    tc = cfg.get("team") or {}
    by_color = tc.get("method", "color") == "color"
    per_tl = by_color and bool(tc.get("per_tracklet", False))
    if per_tl:
        add_color_inputs(inp, seq_dir)
        per_tl = inp["color"] is not None
    fst = filter_dets(inp, fc) if fc.get("enabled", True) else {}
    n_relabel = relabel_dets(inp["dets"], inp.get("team")) if by_color else 0     # class detector -> class theo màu
    common = {**tcfg.get("common", {}), "classes": CLASSES}
    a = time.time()
    df, info = run_one(inp, name, spec, common, "class")
    t_track = time.time() - a
    a = time.time()
    n_split = 0
    centers, tinfo = team_centers(df, inp, tc) if per_tl else (None, {})
    if centers is not None:                 # đội theo tâm màu học trên tracklet, chỉ 0/1 (không nhấp nháy "khác")
        rows_team = box_team_nearest(df, tinfo, centers)
    else:
        rows_team = det_team_rows(df, inp["dets"], inp.get("team"))
    if fc.get("enabled", True) and fc.get("team_split", True):
        df_s, n_split = split_by_team(df, rows_team, int(fc.get("team_split_min", 25)))
    else:
        df_s = df
    mp = ROOT / "configs" / "merge.yaml"
    mcfg = yaml.safe_load(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    cn = class_names(inp["dets"])
    feat = inp["reid"] if mcfg.get("feature", "reid") == "reid" else inp["app"]
    margs = {**mcfg, "thresh": float(cfg.get("merge_thresh", 0.6)), "fps": inp["fps"]}
    tl = None
    if centers is not None:                 # đội + vai trò theo tracklet -> cột team_id / class_id
        df_s, tl = tracklet_labels(df_s, inp, centers, tinfo["_scale"], tc)
        tl.to_csv(out / "tracklet_teams.csv", index=False)
    if fc.get("enabled", True) and fc.get("team_split", True):     # chỉ nối tracklet cùng đội
        tt = pd.Series(df_s.team_id.to_numpy() if tl is not None else
                       det_team_rows(df_s, inp["dets"], inp.get("team")), index=df_s.index)
        grp = df_s.track_id.map(tt[tt.isin([0, 1])].groupby(df_s.track_id).agg(
            lambda r: int(r.value_counts().idxmax()))).fillna(-1)
        parts, mst = [], {"n_ids_before": int(df_s.track_id.nunique()), "n_merged": 0}
        for _, g in df_s.groupby(grp):
            m_, st_ = merge_tracks(g.reset_index(drop=True), inp["dets"], feat, cn, **margs)
            parts.append(m_)
            mst["n_merged"] += int(st_.get("n_merged", 0))
        merged = pd.concat(parts).sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
        mst["n_ids_after"] = int(merged.track_id.nunique())
    else:
        merged, mst = merge_tracks(df_s, inp["dets"], feat, cn, **margs)
    t_merge = time.time() - a
    a = time.time()
    final, pst = postprocess_tracks(merged, max_gap=int(cfg.get("interp_max_gap", 25)), fps=inp["fps"])
    t_post = time.time() - a
    save_tracks_csv(df, out / "tracks_raw.csv")
    final.to_csv(out / "tracks.csv", index=False, float_format="%.3f")       # giữ cột is_interp
    n, fps = inp["n"], inp["fps"]
    return {"tracker": name, "checkpoint": spec.get("checkpoint"), "time_s": {"track": t_track, "merge": t_merge,
            "interp": t_post}, "proxy_raw": proxy_stats(df, n, fps), "proxy_merged": proxy_stats(merged, n, fps),
            "proxy_final": proxy_stats(final, n, fps), "merge": mst, "interp": pst, "filter": fst,
            "team_splits": n_split, "class_relabel_by_color": n_relabel,
            "team_per_tracklet": None if centers is None else {
                **{k: v for k, v in tinfo.items() if not k.startswith("_")},
                "tracklets_by_role": tl.role.value_counts().to_dict(),
                "referee_by_detector_to_player": int(((tl.role_detector == "referee") & (tl.role == "player")).sum())}}


# ───────────────────────── 4. heat ─────────────────────────
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def track_roles(tracks: pd.DataFrame, seq_dir: Path, relabel: bool = True, from_tracks: bool = False) -> pd.DataFrame:
    """Mỗi track: vai trò (đa số class của bbox khớp, đã sửa theo màu nếu `relabel`) + đội (đa số det_team.npy).
    `from_tracks`: lấy thẳng cột class_id / team_id của tracks.csv (đã gán theo tracklet ở bước track)."""
    if from_tracks:
        real = tracks[tracks.get("is_interp", 0) == 0] if "is_interp" in tracks else tracks
        inv = {v: k for k, v in CLS_ID.items()}
        g = real.groupby("track_id")
        out = pd.DataFrame({"role": g.class_id.agg(lambda r: inv.get(int(r.value_counts().idxmax()), "player")),
                            "team": g.team_id.agg(lambda r: int(r.value_counts().idxmax()))}).reset_index()
        out["team"] = out.team.where(out.team.isin([0, 1]), -1).astype(int)
        return out
    from soccer_tracking.datasets.seq import load_seq
    s = load_seq(seq_dir)
    if relabel:
        from soccer_tracking.team.color_roles import relabel_dets
        relabel_dets(s.dets_by_frame, s.team_by_frame)
    real = tracks[tracks.get("is_interp", 0) == 0] if "is_interp" in tracks else tracks
    rows = []
    for f, g in real.groupby("frame_id"):
        lst = s.dets_by_frame.get(int(f), [])
        if not lst:
            continue
        db = np.array([x.bbox for x in lst], float)
        M = _iou(g[["x1", "y1", "x2", "y2"]].to_numpy(float), db)
        j = M.argmax(1)
        for tid, jj, ok in zip(g.track_id.to_numpy(), j, M.max(1) > 0.5, strict=True):
            if ok:
                rows.append((int(tid), lst[jj].class_name, s.team_by_frame[int(f)][jj] if s.team_by_frame else -1))
    m = pd.DataFrame(rows, columns=["track_id", "role", "team"])
    role = m.groupby("track_id").role.agg(lambda r: r.value_counts().idxmax())
    team = m[m.team.isin([0, 1])].groupby("track_id").team.agg(lambda r: int(r.value_counts().idxmax()))
    out = pd.DataFrame({"role": role}).join(team).reset_index()
    out["team"] = out.team.fillna(-1).astype(int)
    return out


def contact_sheet(files: list[Path], out: Path, cols: int = 4, width: int = 480):
    ims = [cv2.imread(str(p)) for p in files]
    ims = [cv2.resize(i, (width, int(i.shape[0] * width / i.shape[1]))) for i in ims if i is not None]
    if not ims:
        return
    h = max(i.shape[0] for i in ims)
    rows = [np.hstack([np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0))) for i in ims[k:k + cols]]
                      + [np.zeros((h, width, 3), np.uint8)] * (cols - len(ims[k:k + cols])))
            for k in range(0, len(ims), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def fix_roles(tracks: pd.DataFrame, roles: pd.DataFrame, rc: dict) -> pd.DataFrame:
    """Sửa vai trò theo VỊ TRÍ + độ tin cậy (class detector hay sai trên video ngoài SoccerNet):
    - chạy dọc đường biên dọc (|Y| sát 0 hoặc 68) gần hết thời gian -> trọng tài biên / người ngoài sân
    - gần như luôn trong vòng cấm (>= 95%) và vị trí trung vị cách đường biên ngang <= 8 m -> thủ môn
    - track "ma" (box trên cỏ trống): conf trung bình thấp, hoặc gần như không di chuyển."""
    r = roles.set_index("track_id").copy()
    r["role_detector"] = r.role
    real = tracks[(tracks.get("is_interp", 0) == 0) & (tracks.conf > 0)] if "is_interp" in tracks else tracks
    edge = float(rc.get("touchline_m", 1.5))
    gx = float(rc.get("gk_depth_m", 8.0))
    frac = float(rc.get("min_fraction", 0.85))
    for tid, g in real.groupby("track_id"):
        if tid not in r.index:
            continue
        X, Y = g.X_m.to_numpy(float), g.Y_m.to_numpy(float)
        ok = np.isfinite(X) & np.isfinite(Y)
        if ok.sum() < 25:
            continue
        X, Y = X[ok], Y[ok]
        if np.mean((Y < edge) | (Y > 68 - edge)) >= frac:
            r.loc[tid, "role"] = "referee"
        elif np.mean(((X < 16.5) | (X > 88.5)) & (np.abs(Y - 34) < 20.16)) >= float(rc.get("gk_in_box", 0.95)) \
                and np.median(np.minimum(X, 105 - X)) <= gx:
            r.loc[tid, "role"] = "goalkeeper"
        elif g.conf.mean() < float(rc.get("ghost_conf", 0.45)) or \
                np.hypot(X.std(), Y.std()) < float(rc.get("ghost_move_m", 0.5)):
            r.loc[tid, "role"] = "ghost"
    return r.reset_index()


def run_heat(video: Path, cfg: dict, seq_dir: Path, out: Path, vinfo: dict) -> dict:
    from soccer_tracking.analytics import run as analytics_run
    tracks = pd.read_csv(out / "tracks.csv")
    fps = float(vinfo["fps"])
    tc = cfg.get("team") or {}
    by_color = tc.get("method", "color") == "color"
    roles = track_roles(tracks, seq_dir, by_color, by_color and bool(tc.get("per_tracklet", False)))
    if (cfg.get("roles") or {}).get("by_position", True):
        roles = fix_roles(tracks, roles, cfg.get("roles") or {})
    roles.to_csv(out / "track_roles.csv", index=False)
    pc = cfg["players"]
    min_frames = int(round(float(pc.get("min_seconds", 10)) * fps))
    L = tracks.groupby("track_id").size().rename("n_frames").reset_index()
    roles = roles.merge(L, on="track_id", how="left")
    keep = roles[(roles.role == "player") & (roles.n_frames >= min_frames)]
    pl = tracks[tracks.track_id.isin(keep.track_id)].copy()
    pl["team_id"] = pl.track_id.map(keep.set_index("track_id").team).astype(int)
    pid = int(pl.class_id.mode().iloc[0]) if len(pl) else 2
    pl["class_id"] = pid
    pl.to_csv(out / "tracks_players.csv", index=False, float_format="%.3f")

    acfg = analytics_run.load_cfg(ROOT / "configs" / "analytics.yaml")
    acfg.setdefault("trajectory", {}).update(classes=[pid], min_frames=min_frames)
    acfg.setdefault("heatmap", {}).update(min_frames=min_frames, sigma_m=float(pc.get("sigma_m", 2.0)), per_player=True)
    acfg["outputs"] = {"heatmap": True, "trajectories": True, "video": False}
    mini = bool(cfg["outputs"].get("minimap_video")) and vinfo["frame_step"] == 1 and \
        list(vinfo["source_size"]) == [vinfo["width"], vinfo["height"]]
    import shutil
    shutil.rmtree(out / "heatmap", ignore_errors=True)          # bỏ heatmap của lần chạy trước (ID đã khác)
    s = analytics_run.run_analytics(out / "tracks_players.csv", out, None, video, acfg, fps=fps, make_video=mini)
    files = sorted((out / "heatmap" / "players").glob("*.jpg"))
    contact_sheet(files, out / "heatmap" / "players_grid.jpg")

    rows = []
    for tid, g in pl.groupby("track_id"):
        fr = g.frame_id.to_numpy()
        tm = int(g.team_id.iloc[0])
        rows.append({"player_id": int(tid), "team": "AB"[tm] if tm in (0, 1) else "?",
                     "duration_s": round(len(g) / fps, 1), "first_s": round(fr.min() / fps, 1),
                     "last_s": round(fr.max() / fps, 1), "on_pitch_ratio": round(float(np.isfinite(g.X_m).mean()), 3),
                     "interp_ratio": round(float(g.get("is_interp", pd.Series(0)).mean()), 3),
                     "heatmap": next((p.name for p in files if p.name.startswith(f"player_{int(tid):03d}_")), None)})
    pd.DataFrame(rows).sort_values("duration_s", ascending=False).to_csv(out / "players.csv", index=False)
    rc = roles.role.value_counts().to_dict()
    return {"n_tracks": int(len(roles)), "tracks_by_role": {k: int(v) for k, v in rc.items()},
            "player_tracks_kept": int(len(keep)), "min_seconds": float(pc.get("min_seconds", 10)),
            "players_by_team": {t: int((keep.team == i).sum()) for t, i in (("A", 0), ("B", 1), ("?", -1))},
            "player_time_covered_s": round(float(len(pl) / fps), 1), "heatmaps": len(files),
            "minimap_video": s.get("video")}


def render_tracks(video: Path, out: Path, vinfo: dict):
    """tracks.mp4: box + ID của mọi track (cầu thủ đã giữ: màu theo đội, còn lại xám)."""
    from tqdm import tqdm
    tr = pd.read_csv(out / "tracks.csv")
    pl = pd.read_csv(out / "tracks_players.csv")
    team = pl.groupby("track_id").team_id.first().to_dict()
    rp = out / "track_roles.csv"
    tag = {"goalkeeper": " GK", "referee": " R", "ghost": " ?"}
    role = {} if not rp.exists() else \
        {int(r.track_id): tag.get(r.role, "") for r in pd.read_csv(rp).itertuples()}
    by = {f: g for f, g in tr.groupby("frame_id")}
    frames, _ = frames_of(video, {"target_fps": vinfo["fps"], "max_height": vinfo["height"]})
    vw = cv2.VideoWriter(str(out / "tracks.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), vinfo["fps"],
                         (vinfo["width"], vinfo["height"]))
    col = {0: (60, 60, 230), 1: (230, 160, 40), -1: (40, 220, 220)}
    for t, f in tqdm(frames, total=int(tr.frame_id.max()) + 1, desc="tracks.mp4", unit="frame"):
        if t > tr.frame_id.max():
            break
        for r in by.get(t, pd.DataFrame()).itertuples():
            c = col.get(team.get(r.track_id, -9), (150, 150, 150))
            cv2.rectangle(f, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
            lab = f"{r.track_id}{role.get(int(r.track_id), '')}"
            cv2.putText(f, lab, (int(r.x1), int(r.y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        vw.write(f)
    vw.release()


# ───────────────────────── điều phối ─────────────────────────
def write_report(out: Path, rep: dict):
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    n = rep.get("scan", {}).get("n_frames")
    L = [f"# {rep['clip']}", "", f"Video: {rep['video']}", ""]
    if "n_dets" in rep.get("scan", {}):
        sc = rep["scan"]
        v = sc["video"]
        L += [f"- {n} frame ({n / v['fps']:.0f} s, {v['fps']:.0f} fps, {v['width']}x{v['height']}; "
              f"lấy 1/{v['frame_step']} frame của video {v['fps_source']:.0f} fps)",
              f"- {sc['n_dets']} bbox ({sc['n_dets'] / n:.1f}/frame), {sc['n_shots']} cảnh (shot)",
              f"- H: NBJW đạt {sc['nbjw_ok']:.0%} frame thử, có H {sc['H_coverage']:.0%} frame "
              f"(ghép trung vị {sc['H_fused']:.0%})", ""]
    if "track" in rep:
        tk = rep["track"]
        L += [f"## Tracking: {tk['tracker']} + nối ReID + nội suy", "",
              "| Giai đoạn | Số ID | ID mới/phút | Độ dài TB (frame) | Track < 1 s |", "|---|---|---|---|---|"]
        for k, lab in (("proxy_raw", "tracker"), ("proxy_merged", "+ nối ReID"), ("proxy_final", "+ nội suy")):
            p = tk[k]
            L.append(f"| {lab} | {p.get('n_ids')} | {p.get('id_births_per_min', 0):.1f} | "
                     f"{p.get('mean_track_len_frames', 0):.0f} | {p.get('short_tracks_lt_1s')} |")
        L.append("")
    if "heat" in rep:
        h = rep["heat"]
        pt = h["players_by_team"]
        L += ["## Heatmap", "", f"- Track theo vai trò: {h['tracks_by_role']}",
              f"- Giữ {h['player_tracks_kept']} track cầu thủ dài >= {h['min_seconds']:.0f} s "
              f"(đội A {pt['A']}, đội B {pt['B']}, chưa rõ {pt['?']})",
              f"- {h['heatmaps']} heatmap: heatmap/players/, tổng hợp heatmap/players_grid.jpg, "
              "danh sách players.csv", ""]
    L += ["## Thời gian", "", "| Bước | Giây | FPS |", "|---|---|---|"]
    tot = 0.0
    for k, v in rep["time_s"].items():
        tot += v
        L.append(f"| {k} | {v:.1f} | {(n / v) if (n and v) else 0:.1f} |")
    L.append(f"| **tổng** | **{tot:.1f}** | **{(n / tot) if (n and tot) else 0:.1f}** |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


def process(video: Path, cfg: dict, start: str = "scan"):
    clip = video.stem
    out = Path(cfg["output_dir"]) / clip
    seq_dir = out / "seq"
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "report.json"
    rep = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    rep.update(clip=clip, video=str(video), config=cfg)
    rep.setdefault("time_s", {})
    key = scan_key(cfg)
    done = seq_dir / "scan_done.json"
    if STEPS.index(start) > 0 and not (done.exists() and json.loads(done.read_text(encoding="utf-8")) == key):
        print("cấu hình bước scan đã đổi hoặc chưa quét -> chạy lại từ scan")
        start = "scan"
    print(f"== {clip} -> {out}  (từ bước {start})")
    T = defaultdict(float)
    if start == "scan":
        if done.exists():
            done.unlink()
        rep["scan"] = run_scan(video, cfg, seq_dir, T)
        rep["time_s"] = {f"scan.{k}": round(v, 2) for k, v in T.items()}
        done.write_text(json.dumps(key), encoding="utf-8")
    else:
        si = seq_dir / "scan_info.json"
        if si.exists():
            rep["scan"] = json.loads(si.read_text(encoding="utf-8"))
        elif "scan" not in rep:                 # lần chạy trước dừng trước khi ghi report.json
            info = json.loads((seq_dir / "seqinfo.json").read_text(encoding="utf-8"))
            rep["scan"] = {"n_frames": info["n_frames"], "video": info["video_info"]}
    (seq_dir / "scan_info.json").write_text(json.dumps(rep["scan"], default=float), encoding="utf-8")
    vinfo = rep["scan"]["video"]
    if STEPS.index(start) <= 1:
        a = time.time()
        rep["team"] = run_team(video, cfg, seq_dir, vinfo)
        rep["time_s"]["team"] = round(time.time() - a, 2)
    if STEPS.index(start) <= 2:
        rep["track"] = run_track(cfg, seq_dir, out)
        for k, v in rep["track"]["time_s"].items():
            rep["time_s"][k] = round(v, 2)
    a = time.time()
    rep["heat"] = run_heat(video, cfg, seq_dir, out, vinfo)
    rep["time_s"]["heatmap"] = round(time.time() - a, 2)
    if cfg["outputs"].get("tracks_video"):
        a = time.time()
        render_tracks(video, out, vinfo)
        rep["time_s"]["tracks_video"] = round(time.time() - a, 2)
    write_report(out, rep)
    print(f"\n✅ {clip}: {rep['heat']['heatmaps']} heatmap -> {out / 'heatmap' / 'players'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Video thật -> heatmap từng cầu thủ (YOLO + NBJW/GMC + ReID + tracker)")
    ap.add_argument("--config", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", type=Path, nargs="+")
    g.add_argument("--all", action="store_true", help="mọi video trong input_dir")
    ap.add_argument("--from", dest="start", choices=STEPS, default="scan",
                    help="chạy lại từ bước này (bước trước dùng kết quả cũ nếu cấu hình không đổi)")
    ap.add_argument("--output", type=Path, default=None, help="ghi đè output_dir trong config")
    ap.add_argument("--skip-done", action="store_true", help="--all: bỏ qua clip đã có report.md")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.output:
        cfg["output_dir"] = str(a.output.resolve())
    vids = [p.resolve() for p in a.video] if a.video else \
        sorted(p for p in Path(cfg["input_dir"]).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        print(f"Không có video trong {cfg['input_dir']}")
        return 1
    os.chdir(ROOT)                          # checkpoint trong configs/tracker.yaml tính từ thư mục repo
    fail = []
    for v in vids:
        if a.skip_done and (Path(cfg["output_dir"]) / v.stem / "report.md").exists():
            print(f"bỏ qua {v.name} (đã xong)")
            continue
        try:
            process(v, cfg, a.start)
        except Exception as e:              # một clip lỗi không chặn các clip sau
            import traceback
            traceback.print_exc()
            fail.append(f"{v.name}: {e}")
    if fail:
        print("\n❌ lỗi:\n  " + "\n  ".join(fail))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
