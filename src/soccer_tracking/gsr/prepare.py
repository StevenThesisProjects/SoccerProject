"""Bước 1/3 - SoccerNet-GSR -> sequence chuẩn của dự án (datasets/seq.py).

    python -m soccer_tracking.gsr.prepare --data data/SoccerNetGS --split valid \
        --det-source gt --h-mode gt [--max-seqs 5] [--appearance]

Mỗi video -> <out>/seqs/<split>/SNGS-xxx/
    detections_v2.parquet (+ .meta.json)  detection cho tracker
    H_per_frame.npy                       H ảnh -> sân (mét, toạ độ dự án), NaN = không có
    gt.txt                                GT MOT (bbox ảnh) để chấm HOTA/IDF1 trên ảnh và để tune
    sn_frames.json                        image_id SoccerNet của từng frame (để xuất predictions)
    H_quality.csv                         lỗi H từng frame so với điểm GT trên sân (mét)
    seqinfo.json, [appearance.npy]

--det-source
    gt    bbox GT, conf = 1 ("oracle"): chỉ đo phần tracking, so sánh công bằng giữa các tracker.
    yolo  chạy best.pt của nhóm trên img1/ (cần ultralytics): đo cả hệ thống detection + tracking.
          --model yolo11l.pt (COCO, tự tải): chỉ lấy class person và coi là player (không tách trọng tài).
--h-mode
    gt    H khớp từ điểm GT mỗi frame (3 điểm đáy bbox ↔ bbox_pitch): calibration "hoàn hảo" -> cận trên.
    gmc   H của frame neo lấy từ GT (giả lập click calibration), các frame khác lan truyền bằng GMC của P2
          (homography/dynamic.py) -> đo đúng pipeline P2 + P3 của nhóm.
    none  không có H -> tracker lùi về pixel (không chấm được trên mặt sân).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ..datasets.seq import write_seq
from ..homography.geometry import normalize_h
from . import DEFAULT_OUT
from .format import (
    correspondences,
    fit_h,
    frame_images,
    gt_detections,
    gt_mot,
    homography_errors,
    image_paths,
    is_labeled,
    load_labels,
    objects_df,
)


def list_sequences(data_root: Path, split: str, names=None, max_seqs: int | None = None) -> list[Path]:
    d = Path(data_root) / split
    if not d.exists():
        raise FileNotFoundError(
            f"Không thấy {d}. Tải dataset theo docs/reference/soccernet_gsr.md (scripts/download_gsr.py)."
        )
    seqs = sorted(p for p in d.iterdir() if (p / "Labels-GameState.json").exists())
    if names:
        seqs = [p for p in seqs if p.name in set(names)]
    return seqs[:max_seqs] if max_seqs else seqs


# ───────────────────────── H ─────────────────────────
def gt_homographies(obj: pd.DataFrame, n: int, ransac_m: float = 0.5):
    H = np.full((n, 3, 3), np.nan)
    rows = []
    groups = obj.groupby("frame_id")
    for f in range(n):
        if f not in groups.groups:
            rows.append({"frame_id": f, "ok": False, "n_people": 0})
            continue
        img, pit = correspondences(groups.get_group(f))
        Hf, st = fit_h(img, pit, ransac_m)
        if Hf is not None:
            H[f] = Hf
        rows.append({"frame_id": f, **st})
    return H, pd.DataFrame(rows)


def h_quality(H: np.ndarray, obj: pd.DataFrame) -> pd.DataFrame:
    """Lỗi (mét) của H so với điểm GT trên sân - dùng chung cho h-mode gt và gmc."""
    rows = []
    for f, g in obj.groupby("frame_id"):
        img, pit = correspondences(g)
        if len(img) == 0:
            continue
        if not np.all(np.isfinite(H[f])):
            rows.append({"frame_id": int(f), "has_H": False})
            continue
        e = homography_errors(H[f], img, pit)
        rows.append({"frame_id": int(f), "has_H": True, "n_pts": len(e), "median_m": float(np.median(e)),
                     "p95_m": float(np.percentile(e, 95)), "max_m": float(np.max(e))})
    return pd.DataFrame(rows)


def _shot_cuts(paths: list[Path], thresh: float = 0.6, scale: float = 0.25) -> list[int]:
    prev, cuts = None, []
    for i, p in enumerate(paths):
        f = cv2.imread(str(p))
        if f is None:
            continue
        small = cv2.resize(f, None, fx=scale, fy=scale)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL) < thresh:
            cuts.append(i)
        prev = hist
    return cuts


def window_anchor(H_out: np.ndarray, start: int, end: int, anchor_frame: int, obj: pd.DataFrame, window: int,
                  ransac_m: float = 0.7, step: int = 2, min_points: int = 60) -> dict:
    """Tinh chỉnh H neo của MỘT shot bằng điểm GT trong `window` frame đầu của shot (giả lập calibration nhiều điểm).

    H neo khớp từ cầu thủ của đúng 1 frame chỉ ràng buộc vùng sân nhỏ quanh họ => ngoại suy sai vài mét khi camera quay
    sang vùng khác (SNGS-118: 1.9 -> 6.5 m trong 100 frame, dù GMC giữ chuyển động rất tốt). Ở đây gom điểm nhiều frame
    đầu shot, đưa về hệ pixel của frame neo bằng chính M_t của GMC (M_t = H_a^-1 · H_t), rồi khớp lại H_a:
        H_t' = H_a' · M_t = (Hn · H_a^-1) · H_t     (áp cho mọi frame của shot)
    Yêu cầu H_out của shot sinh bằng GMC (không tái neo theo vạch giữa chừng). Sửa H_out tại chỗ.
    """
    Ha = H_out[anchor_frame]
    if not np.all(np.isfinite(Ha)):
        return {"ok": False, "reason": "no_anchor"}
    Hi = np.linalg.inv(Ha)
    src, dst = [], []
    sub = obj[(obj.frame_id >= anchor_frame) & (obj.frame_id <= min(end, start + window))]
    for f, g in sub.groupby("frame_id"):
        if (f - anchor_frame) % step or not np.all(np.isfinite(H_out[f])):
            continue
        img, pit = correspondences(g)
        if len(img) == 0:
            continue
        q = np.c_[img, np.ones(len(img))] @ (Hi @ H_out[f]).T
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = q[:, :2] / q[:, 2:3]
        good = (q[:, 2] > 1e-9) & np.all(np.isfinite(xy), axis=1)
        src.append(xy[good])
        dst.append(pit[good])
    if not src or sum(map(len, src)) < min_points:
        return {"ok": False, "reason": "few_points", "n_points": int(sum(map(len, src)))}
    src, dst = np.concatenate(src), np.concatenate(dst)
    Hn, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_m)
    if Hn is None or inl is None or inl.mean() < 0.3 or not np.all(np.isfinite(Hn)):
        return {"ok": False, "reason": "ransac_fail", "n_points": int(len(src))}
    corr = Hn @ Hi
    for t in range(start, end + 1):
        if np.all(np.isfinite(H_out[t])):
            H_out[t] = normalize_h(corr @ H_out[t])
    return {"ok": True, "n_points": int(len(src)), "inlier_ratio": float(inl.mean())}


def gmc_homographies(paths: list[Path], H_gt: np.ndarray, dets_by_frame: dict, hcfg: dict,
                     anchor_every: int | None = None, obj: pd.DataFrame | None = None,
                     anchor_window: int | None = None, report: list | None = None) -> np.ndarray:
    """Neo bằng H GT ở frame đầu mỗi shot (+ mỗi `anchor_every` frame nếu đặt), còn lại lan truyền bằng GMC (P2).

    `anchor_window` (cần `obj`): sau khi lan truyền, khớp lại H neo của từng shot bằng điểm GT của N frame đầu
    shot (xem `window_anchor`) - giả lập calibration nhiều điểm thay vì chỉ cầu thủ của một frame. `report` (list) nhận
    thông tin mỗi shot."""
    from ..homography.dynamic import _CompactLines, propagate_shot
    from ..homography.gmc import CameraMotion, build_mask, ground_mask
    from ..homography.lines import LineMap
    from ..homography.pitch import PitchTemplate
    from ..homography.shots import new_shots

    n = len(paths)
    first = cv2.imread(str(paths[0]))
    hgt, wid = first.shape[:2]
    cuts = _shot_cuts(paths, hcfg.get("calibration", {}).get("shot_cut_thresh", 0.6))
    shots = new_shots("img1", (wid, hgt), n, 25.0, cuts)
    for sh in shots["shots"]:
        cand = [f for f in range(sh["start"], sh["end"] + 1) if np.all(np.isfinite(H_gt[f]))]
        if not cand:
            continue
        frames = [cand[0]]
        if anchor_every:
            frames += [f for f in cand if f - cand[0] >= anchor_every and (f - cand[0]) % anchor_every == 0]
        sh["anchors"] = [{"frame": int(f), "H": H_gt[f]} for f in frames]

    gcfg, dcfg = hcfg.get("gmc", {}), hcfg.get("drift", {})
    cm = CameraMotion(gcfg.get("method", "lk"), gcfg.get("scale", 0.5), gcfg.get("n_features", 3000),
                      gcfg.get("ransac_px", 2.0), gcfg.get("min_inliers", 40))
    pitch = PitchTemplate(hcfg.get("pitch", {}).get("length", 105.0), hcfg.get("pitch", {}).get("width", 68.0))
    check_every = int(dcfg.get("check_every", 5))
    H_out = np.full((n, 3, 3), np.nan)
    info = [{"frame": i, "shot_id": None, "status": "no_anchor"} for i in range(n)]
    for sh in shots["shots"]:
        if not sh["anchors"]:
            continue
        grays, masks, lines = {}, {}, {}
        for t in range(sh["start"], sh["end"] + 1):
            f = cv2.imread(str(paths[t]))
            boxes = np.array([d.bbox for d in dets_by_frame.get(t, [])], float).reshape(-1, 4)
            grays[t] = cm.prepare(f)
            masks[t] = build_mask(f.shape[:2], boxes, gcfg.get("overlay_rects") or None, gcfg.get("box_pad_px", 8),
                                  cm.scale)
            if gcfg.get("ground_only", False):
                masks[t] = cv2.bitwise_and(masks[t], ground_mask(f, cm.scale))
            if dcfg.get("enabled", True) and (t - sh["start"]) % check_every == 0:
                lines[t] = _CompactLines(LineMap.from_frame(f, dcfg.get("line_scale", 0.5), boxes))
        propagate_shot(sh, grays, masks, lines, cm, hcfg, pitch, H_out, info)
        rec = {"start": sh["start"], "end": sh["end"], "anchors": [a["frame"] for a in sh["anchors"]]}
        if anchor_window and obj is not None and len(sh["anchors"]) == 1:
            rec["window_anchor"] = window_anchor(H_out, sh["start"], sh["end"], sh["anchors"][0]["frame"], obj,
                                                 anchor_window)
        if report is not None:
            report.append(rec)
    return H_out


def pitch_motion_stats(obj: pd.DataFrame, fps: float = 25.0) -> dict:
    """Độ "rung" toạ độ sân của GT: sai phân bậc 2 vị trí chân (m) và tốc độ (m/s) giữa các frame liên tiếp.

    Cầu thủ thật: tốc độ ≤ ~10 m/s, sai phân bậc 2 cỡ vài cm. Giá trị lớn = calibration rung -> tracker trên mặt sân
    sẽ kém (xem docs/reference/review_p3.md §4.1)."""
    o = obj[(obj.role != "ball") & obj.x_bottom_middle.notna()].sort_values(["track_id", "frame_id"])
    acc, spd = [], []
    for _, g in o.groupby("track_id"):
        f = g.frame_id.to_numpy()
        xy = g[["x_bottom_middle", "y_bottom_middle"]].to_numpy(float)
        c1 = np.diff(f) == 1
        spd.append(np.linalg.norm(np.diff(xy, axis=0), axis=1)[c1] * fps)
        if len(f) > 2:
            c2 = (f[2:] - f[:-2]) == 2
            acc.append(np.linalg.norm(xy[2:] - 2 * xy[1:-1] + xy[:-2], axis=1)[c2])
    acc = np.concatenate(acc) if acc else np.array([np.nan])
    spd = np.concatenate(spd) if spd else np.array([np.nan])
    return {"gt_pitch_jitter_m": float(np.nanmedian(acc)), "gt_speed_p95": float(np.nanpercentile(spd, 95)),
            "gt_speed_gt10_ratio": float(np.nanmean(spd > 10))}


# ───────────────────────── detection ─────────────────────────
def yolo_detections(model_path: Path, paths: list[Path], step1_cfg: dict) -> dict:
    """Chạy detector của nhóm trên ảnh img1/ (cùng tham số configs/step1.yaml)."""
    from ultralytics import YOLO

    from ..step1_detect import pick_device
    from ..types import Detection
    model = YOLO(str(model_path))
    names = dict(model.names)
    classes = step1_cfg.get("classes")
    coco = "person" in names.values() and "player" not in names.values()
    if coco:                       # model COCO (vd yolo11l.pt): chỉ lấy class person, coi mọi người là player
        classes = [k for k, v in names.items() if v == "person"]
        names = {k: ("player" if v == "person" else v) for k, v in names.items()}
    device = pick_device(step1_cfg.get("device", "auto"))
    half = bool(step1_cfg.get("half", False)) and device != "cpu"
    out = {}
    for f, p in enumerate(tqdm(paths, desc="YOLO", unit="frame", leave=False)):
        img = cv2.imread(str(p))
        r = model.predict(source=img, conf=step1_cfg.get("conf", 0.1), iou=step1_cfg.get("iou", 0.45),
                          imgsz=step1_cfg.get("imgsz", 1280), half=half, device=device,
                          classes=classes, verbose=False)[0]
        lst = []
        if r.boxes is not None and len(r.boxes):
            h, w = img.shape[:2]
            xyxy = r.boxes.xyxy.cpu().numpy().astype(float)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
            for b, c, k in zip(xyxy, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), strict=True):
                cls_id = 2 if coco else int(k)          # 2 = player trong ROLE_TO_CLASS
                lst.append(Detection(f, tuple(map(float, b)), float(c), cls_id, str(names[int(k)]), len(lst)))
        out[f] = lst
    return out


def appearance_features(paths: list[Path], dets_by_frame: dict) -> dict:
    from ..appearance import DIM, torso_hist
    out = {}
    for f, p in enumerate(tqdm(paths, desc="appearance", unit="frame", leave=False)):
        img = cv2.imread(str(p))
        out[f] = np.array([torso_hist(img, d.bbox) for d in dets_by_frame.get(f, [])], np.float32).reshape(-1, DIM)
    return out


# ───────────────────────── main ─────────────────────────
def prepare_sequence(seq_dir: Path, out_dir: Path, split: str, det_source: str = "gt", h_mode: str = "gt",
                     model: Path | None = None, step1_cfg: dict | None = None, hcfg: dict | None = None,
                     anchor_every: int | None = None, appearance: bool = False,
                     anchor_window: int | None = None) -> dict:
    data = load_labels(seq_dir / "Labels-GameState.json")
    info = data.get("info", {})
    images = frame_images(data)
    n = len(images)
    size = (int(images[0].get("width", 1920)), int(images[0].get("height", 1080)))
    labeled = {i for i, im in enumerate(images) if is_labeled(im)}
    obj = objects_df(data)
    paths = image_paths(seq_dir, images, data)
    need_img = det_source == "yolo" or h_mode == "gmc" or appearance
    if need_img and not paths[0].exists():
        raise FileNotFoundError(f"{seq_dir.name}: thiếu ảnh {paths[0]} (cần cho yolo / gmc / appearance)")

    dets = gt_detections(obj, n, size) if det_source == "gt" else yolo_detections(model, paths, step1_cfg or {})
    shot_report: list = []
    H_gt, hfit = gt_homographies(obj, n)
    if h_mode == "gt":
        H = H_gt
    elif h_mode == "gmc":
        H = gmc_homographies(paths, H_gt, dets, hcfg or {}, anchor_every, obj, anchor_window, shot_report)
    else:
        H = None
    app = appearance_features(paths, dets) if appearance else None
    fps = float(info.get("frame_rate", 25) or 25)
    sinfo = {"fps": fps, "width": size[0], "height": size[1], "n_frames": n, "split": split,
             "source": f"SoccerNet-GSR {info.get('version', '?')}", "license": "SoccerNet NDA - không phân phối lại",
             "det_source": det_source, "h_mode": h_mode, "anchor_every": anchor_every,
             "anchor_window": anchor_window}
    d = write_seq(out_dir, seq_dir.name, dets, sinfo, gt_mot(obj, labeled), H, app, None)
    (d / "sn_frames.json").write_text(json.dumps({
        "name": seq_dir.name, "video_id": str(info.get("id", seq_dir.name.split("-")[-1])), "split": split,
        "image_ids": [str(im["image_id"]) for im in images], "labeled": sorted(labeled)}), encoding="utf-8")
    gate_stats = {}
    if H is not None and h_mode == "gmc" and need_img:
        from ..homography.quality import gate_from_cfg, gate_sequence, measure_lines, save_gate
        gcfg_ = gate_from_cfg(hcfg)
        boxes = {f: np.array([x.bbox for x in lst], float).reshape(-1, 4) for f, lst in dets.items()}
        lm_ = measure_lines(H, lambda t: cv2.imread(str(paths[t])), gcfg_, boxes)
        gate = gate_sequence(H, size, lm_, gcfg_)
        save_gate(d / "H_gate.npz", gate)
        gate_stats = {"gate_valid_ratio": float(gate.valid.mean()), **{f"gate_{k}": v for k, v in
                                                                      gate.summary()["reasons"].items()}}
    (d / "H_info.json").write_text(json.dumps({"h_mode": h_mode, "anchor_window": anchor_window, "shots": shot_report},
                                              indent=1), encoding="utf-8")
    q = h_quality(H if H is not None else np.full((n, 3, 3), np.nan), obj)
    q.to_csv(d / "H_quality.csv", index=False)
    hq = q[q.get("has_H", pd.Series(dtype=bool)) == True] if len(q) else q  # noqa: E712
    return {"seq": seq_dir.name, "n_frames": n, "n_labeled": len(labeled), "n_dets": sum(map(len, dets.values())),
            "gt_ids": int(obj[obj.role != "ball"].track_id.nunique()),
            "H_coverage": float(len(hq) / max(len(q), 1)),
            "H_median_m": float(hq["median_m"].median()) if len(hq) else float("nan"),
            "H_p95_m": float(hq["p95_m"].median()) if len(hq) else float("nan"),
            "gt_fit_ok": float(hfit["ok"].mean()), **gate_stats, **pitch_motion_stats(obj, fps)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bước 1/3: SoccerNet-GSR -> sequence chuẩn")
    ap.add_argument("--data", type=Path, required=True, help="thư mục SoccerNetGS (chứa train/valid/test)")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--seqs", nargs="*", default=None, help="chỉ lấy các video này (vd SNGS-021)")
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--det-source", choices=["gt", "yolo"], default="gt")
    ap.add_argument("--model", type=Path, default=Path("data/models/gsr_yolo11m_1280.pt"))
    ap.add_argument("--step1-config", type=Path, default=Path("configs/step1.yaml"))
    ap.add_argument("--imgsz", type=int, default=None,
                    help="det-source yolo: ghi đè imgsz của step1.yaml. best.pt được train ở 640; chạy ở 1280 thì "
                         "cầu thủ to gấp đôi lúc train, model bắt từng chân/thân thay vì cả người")
    ap.add_argument("--h-mode", choices=["gt", "gmc", "none"], default="gt")
    ap.add_argument("--homography-config", type=Path, default=Path("configs/homography.yaml"))
    ap.add_argument("--anchor-every", type=int, default=None, help="h-mode gmc: neo lại bằng GT mỗi N frame")
    ap.add_argument("--anchor-window", type=int, default=80,
                    help="h-mode gmc: khớp lại H neo mỗi shot bằng điểm GT của N frame đầu shot (giả lập calibration "
                         "nhiều điểm). 0 = chỉ dùng cầu thủ của 1 frame (cách cũ, sai số lớn)")
    ap.add_argument("--ground-only", type=int, default=1, choices=[0, 1],
                    help="h-mode gmc: GMC chỉ lấy feature trên mặt cỏ (mặc định 1; trên 3 video test: 64 %% frame "
                         "sai số < 2 m so với 44 %% khi dùng cả khán đài/biển quảng cáo)")
    ap.add_argument("--no-drift", action="store_true",
                    help="h-mode gmc: tắt tái neo theo vạch trắng (GMC thuần; cần cho --anchor-window ổn định)")
    ap.add_argument("--appearance", action="store_true", help="tính histogram màu áo (cần img1/)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="bỏ qua sequence đã chuẩn bị xong (có seqinfo.json) - để chạy tiếp khi bị ngắt giữa chừng")
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    a = ap.parse_args(argv)

    step1_cfg = yaml.safe_load(a.step1_config.read_text(encoding="utf-8")) if a.step1_config.exists() else {}
    if a.imgsz:
        step1_cfg["imgsz"] = a.imgsz
    hcfg = yaml.safe_load(a.homography_config.read_text(encoding="utf-8")) if a.homography_config.exists() else {}
    if a.no_drift:
        hcfg.setdefault("drift", {})["enabled"] = False
    if a.ground_only:
        hcfg.setdefault("gmc", {})["ground_only"] = True
    seqs = list_sequences(a.data, a.split, a.seqs, a.max_seqs)
    rows = []
    for s in tqdm(seqs, desc=f"prepare {a.split}", unit="seq"):
        if a.skip_existing and (a.out / "seqs" / a.split / s.name / "seqinfo.json").exists():
            tqdm.write(f"  {s.name}: đã có -> bỏ qua")
            continue
        r = prepare_sequence(s, a.out / "seqs" / a.split / s.name, a.split, a.det_source, a.h_mode, a.model,
                             step1_cfg, hcfg, a.anchor_every, a.appearance, a.anchor_window or None)
        rows.append(r)
        tqdm.write(f"  {r['seq']}: {r['n_frames']} frame, {r['n_dets']} det, {r['gt_ids']} GT id, "
                   f"H {r['H_coverage']:.0%} frame, lỗi H median {r['H_median_m']:.2f} m, "
                   f"rung GT {r['gt_pitch_jitter_m']:.2f} m, tốc độ P95 {r['gt_speed_p95']:.1f} m/s")
    rep = pd.DataFrame(rows)
    if len(rep) and (rep.gt_speed_p95 > 15).any():
        print("⚠️  Toạ độ sân của GT rung mạnh (tốc độ P95 > 15 m/s) ở: "
              + ", ".join(rep.seq[rep.gt_speed_p95 > 15]) + " -> kết quả tracker trên mặt sân sẽ bị ảnh hưởng.")
    (a.out / "results").mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.out / "results" / f"prepare_{a.split}.csv", index=False)
    print(f"✅ {len(rep)} sequence -> {a.out / 'seqs' / a.split}")


if __name__ == "__main__":
    main()
