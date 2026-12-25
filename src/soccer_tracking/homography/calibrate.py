"""Calibration thủ công H theo shot (Task 2.3).

    # 1) tạo H_shots.json (tự phát hiện cắt cảnh -> danh sách shot)
    python -m soccer_tracking.homography.calibrate init  --video data/videos/clip01.mp4
    # 2) click >= 4 giao điểm vạch tại frame neo của mỗi shot (nên chọn frame đầu shot)
    python -m soccer_tracking.homography.calibrate click --video data/videos/clip01.mp4 --frame 0
    # 3) xuất ảnh kiểm tra (vạch + lưới 5 m chiếu lên frame, frame chiếu xuống top-view)
    python -m soccer_tracking.homography.calibrate check --video data/videos/clip01.mp4

Không có màn hình (server/Colab): dùng --points file.json ([{"name": "half_top", "u": .., "v": ..}, ...]).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .common import default_dir, load_config, read_frame, video_meta
from .geometry import degeneracy_report, estimate_homography, is_plausible, reprojection_errors
from .gmc import detect_shot_cuts
from .lines import LineMap, line_residual, refine_with_lines
from .pitch import Minimap, PitchTemplate, draw_template_on_frame
from .shots import load_shots, new_shots, put_anchor, save_shots


def _pitch(cfg: dict, shots: dict | None = None) -> PitchTemplate:
    p = (shots or {}).get("pitch") or cfg.get("pitch", {})
    return PitchTemplate(float(p.get("length", 105.0)), float(p.get("width", 68.0)))


def _boxes_for_frame(video: Path, frame_id: int) -> np.ndarray | None:
    """bbox cầu thủ của frame (nếu đã chạy step1) - để loại khỏi mask vạch."""
    p = Path("outputs") / video.stem / "step1" / "detections_v2.parquet"
    if not p.exists():
        return None
    from ..io import load_detections
    df, _ = load_detections(p, as_dataframe=True)
    d = df[df.frame_id == frame_id]
    return d[["x1", "y1", "x2", "y2"]].to_numpy() if len(d) else None


def fit_anchor(frame: np.ndarray, points: list[dict], pitch: PitchTemplate, cfg: dict,
               boxes=None, refine: bool = True) -> tuple[np.ndarray, list[dict], dict]:
    """Từ điểm click -> H (RANSAC) -> (tuỳ chọn) refine theo vạch. Trả (H, points+inlier, stats)."""
    ccfg = cfg.get("calibration", {})
    names = [p["name"] for p in points]
    uv = np.array([[p["u"], p["v"]] for p in points], float)
    xy = pitch.xy(names)
    rep = degeneracy_report(uv, xy)
    for w in rep["warnings"]:
        print(f"⚠️  {w}")
    H, inl = estimate_homography(uv, xy, ccfg.get("ransac_thresh_m", 1.0))
    err_m, err_px = reprojection_errors(H, uv[inl], xy[inl])
    stats = {"n_points": len(points), "n_inliers": int(inl.sum()),
             "rmse_m": float(np.sqrt(np.mean(err_m**2))), "max_err_m": float(err_m.max()),
             "rmse_px": float(np.sqrt(np.mean(err_px**2))), "refined": False}
    lm = LineMap.from_frame(frame, scale=cfg.get("drift", {}).get("line_scale", 0.5), exclude_boxes=boxes)
    stats["line_residual_px"] = line_residual(H, lm, pitch)["median_px"]
    if refine:
        H2, info = refine_with_lines(H, lm, pitch)
        if info["ok"]:
            e2_m, e2_px = reprojection_errors(H2, uv[inl], xy[inl])
            rmse2_px = float(np.sqrt(np.mean(e2_px**2)))
            # chỉ nhận nếu vẫn khớp điểm click trên ẢNH (tránh refine trượt sang vạch khác).
            # So sánh bằng pixel: sai số click ~ vài px; đổi ra mét thì điểm ở xa bị phóng đại.
            if rmse2_px <= max(4.0, 2.5 * stats["rmse_px"]):
                H = H2
                stats.update(refined=True, rmse_after_refine_px=rmse2_px,
                             rmse_after_refine_m=float(np.sqrt(np.mean(e2_m**2))),
                             line_residual_px=info["after"]["median_px"])
            else:
                print(f"⚠️  Bỏ kết quả refine: điểm click lệch {stats['rmse_px']:.1f} -> {rmse2_px:.1f} px")
    stats["line_residual_px"] = float(stats["line_residual_px"]) if np.isfinite(stats["line_residual_px"]) else None
    pts = [{**p, "X": float(x[0]), "Y": float(x[1]), "inlier": bool(i)}
           for p, x, i in zip(points, xy, inl, strict=True)]
    return H, pts, stats


def check_image(frame: np.ndarray, H: np.ndarray, pitch: PitchTemplate, points: list[dict] | None = None,
                grid: float = 5.0, title: str = "") -> np.ndarray:
    """[frame + vạch/lưới chiếu ngược | frame chiếu xuống top-view]."""
    left = draw_template_on_frame(frame, H, pitch, color=(255, 0, 255), thickness=2, grid_spacing=grid)
    for p in points or []:
        c = (0, 255, 0) if p.get("inlier", True) else (0, 0, 255)
        cv2.drawMarker(left, (int(p["u"]), int(p["v"])), c, cv2.MARKER_CROSS, 22, 3)
        cv2.putText(left, p["name"], (int(p["u"]) + 8, int(p["v"]) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, c, 2, cv2.LINE_AA)
    cv2.putText(left, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    mm = Minimap(pitch, scale=10, margin=4)
    right = mm.warp_frame(frame, H, alpha=0.75)
    # vẽ lại vạch template lên top-view để thấy độ lệch
    for pl in pitch.polylines(step=0.25):
        cv2.polylines(right, [np.int32(mm.to_px(pl))], False, (255, 0, 255), 1, cv2.LINE_AA)
    s = left.shape[0] / right.shape[0]
    right = cv2.resize(right, (int(right.shape[1] * s), left.shape[0]))
    return np.hstack([left, right])


# ═════════════════════════ CLI ═════════════════════════
def cmd_init(a, cfg):
    out = a.shots or default_dir(a.video) / "H_shots.json"
    if out.exists() and not a.force:
        sys.exit(f"❌ {out} đã tồn tại (dùng --force để tạo lại)")
    size, n, fps = video_meta(a.video)
    cuts, n_read, fps = detect_shot_cuts(a.video, cfg.get("calibration", {}).get("shot_cut_thresh", 0.6))
    p = cfg.get("pitch", {})
    d = new_shots(a.video, size, n_read or n, fps, cuts, p.get("length", 105.0), p.get("width", 68.0))
    save_shots(d, out)
    print(f"✅ {len(d['shots'])} shot -> {out}")
    for sh in d["shots"]:
        print(f"   shot {sh['shot_id']}: frame {sh['start']}–{sh['end']}")
    print("   Tiếp: click >= 4 điểm ở frame đầu mỗi shot (calibrate click --frame <start>)")


def cmd_click(a, cfg):
    shots_path = a.shots or default_dir(a.video) / "H_shots.json"
    if not shots_path.exists():
        print("ℹ️  Chưa có H_shots.json -> tạo mới (chạy init trước nếu clip có nhiều shot)")
        size, n, fps = video_meta(a.video)
        p = cfg.get("pitch", {})
        save_shots(new_shots(a.video, size, n, fps, [], p.get("length", 105.0), p.get("width", 68.0)), shots_path)
    shots = load_shots(shots_path)
    pitch = _pitch(cfg, shots)
    frame = read_frame(a.video, a.frame)

    existing = next((x for sh in shots["shots"] for x in sh["anchors"] if x["frame"] == a.frame), None)
    if a.points:
        points = json.loads(Path(a.points).read_text(encoding="utf-8"))
    else:
        from .clicker import Clicker
        points = Clicker(frame, pitch, title=f"{Path(a.video).name}  frame {a.frame}",
                         init_points=(existing or {}).get("points"),
                         ransac_thresh_m=cfg.get("calibration", {}).get("ransac_thresh_m", 1.0)).run()
        if points is None:
            sys.exit("Đã huỷ.")
    if len(points) < 4:
        sys.exit("❌ Cần >= 4 điểm")

    refine = cfg.get("calibration", {}).get("refine_with_lines", True) and not a.no_refine
    H, pts, stats = fit_anchor(frame, points, pitch, cfg, _boxes_for_frame(Path(a.video), a.frame), refine)
    if not is_plausible(H, tuple(shots["frame_size"]), pitch.length, pitch.width):
        print("⚠️  H có vẻ không hợp lý (kiểm tra lại tên landmark / thứ tự click)")
    put_anchor(shots, a.frame, H, pts, stats)
    save_shots(shots, shots_path)

    out_dir = shots_path.parent / "check"
    out_dir.mkdir(parents=True, exist_ok=True)
    img = check_image(frame, H, pitch, pts, cfg.get("calibration", {}).get("grid_spacing_m", 5.0),
                      f"frame {a.frame} | RMSE {stats['rmse_m']:.2f} m | line {stats['line_residual_px'] or 0:.1f}px")
    cv2.imwrite(str(out_dir / f"anchor_f{a.frame:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"✅ Anchor frame {a.frame}: {stats}")
    print(f"   -> {shots_path}\n   -> {out_dir / f'anchor_f{a.frame:05d}.jpg'}")


def cmd_check(a, cfg):
    shots_path = a.shots or default_dir(a.video) / "H_shots.json"
    shots = load_shots(shots_path)
    pitch = _pitch(cfg, shots)
    out_dir = shots_path.parent / "check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sh in shots["shots"]:
        if not sh["anchors"]:
            print(f"⚠️  shot {sh['shot_id']} ({sh['start']}–{sh['end']}) chưa có anchor")
        for an in sh["anchors"]:
            f = read_frame(a.video, an["frame"])
            img = check_image(f, an["H"], pitch, an["points"], 5.0, f"shot {sh['shot_id']} frame {an['frame']}")
            p = out_dir / f"anchor_f{an['frame']:05d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"🖼️  {p}  RMSE {an.get('rmse_m', float('nan')):.2f} m")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 2.3 - Calibration thủ công H theo shot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("init", "click", "check"):
        p = sub.add_parser(name)
        p.add_argument("--video", required=True, type=Path)
        p.add_argument("--shots", type=Path, default=None, help="Mặc định outputs/<clip>/homography/H_shots.json")
        p.add_argument("--config", type=Path, default=None)
        if name == "init":
            p.add_argument("--force", action="store_true")
        if name == "click":
            p.add_argument("--frame", type=int, required=True)
            p.add_argument("--points", type=Path, default=None, help="JSON điểm thay cho click")
            p.add_argument("--no-refine", action="store_true", help="Không tinh chỉnh theo vạch trắng")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"init": cmd_init, "click": cmd_click, "check": cmd_check}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
