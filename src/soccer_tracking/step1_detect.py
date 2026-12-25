"""Step 1 - Player detection (v2, Task 0.1).

Thay đổi so với v1:
  * conf mặc định 0.1 (ByteTrack/OC-SORT cần cả detection conf thấp cho tầng 2).
  * Bỏ trường `crop` (nặng, gây file pkl hàng GB). Crop lại khi cần: det.crop(frame).
  * bbox lưu float (sub-pixel), thêm det_id; đổi `confidence` -> `conf`.
  * Lưu bảng phẳng .parquet (mặc định) hoặc .pkl + detections_v2.meta.json (schema, cfg, video info).
  * Tham số đọc từ configs/step1.yaml, CLI ghi đè. Có --no-video để chạy nhanh.

Chạy:
    python -m soccer_tracking.step1_detect --config configs/step1.yaml \
        --model data/models/gsr_yolo11m_1280.pt --video data/videos/clip01.mp4
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .io import save_detections
from .types import SCHEMA_VERSION, Detection

DEFAULTS: dict = {
    "conf": 0.1,           # ngưỡng detector (thấp, để tracker tự chia high/low)
    "iou": 0.45,           # NMS IoU
    "imgsz": 1280,
    "half": True,          # FP16, chỉ có tác dụng trên CUDA
    "device": "auto",
    "classes": None,       # None = tất cả class
    "max_frames": None,
    "sample_frame": 50,
    "batch": 1,            # >1: gom N frame/lần predict (nhanh hơn trên GPU, tốn VRAM)
    "save_video": True,
    "vis_conf": 0.5,       # chỉ để vẽ: box >= vis_conf màu cam, dưới đó màu xám
    "format": "parquet",   # parquet | pkl
    "outdir": None,        # None -> outputs/<tên video>/step1
}


# ════════════════════════════════════════════════════
# Helpers
def pick_device(requested: str) -> str:
    """Auto-detect GPU nếu requested='auto'; validate nếu chỉ định thủ công."""
    import torch

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            print("⚠️  Yêu cầu CUDA nhưng không có GPU khả dụng -> fallback CPU.")
            return "cpu"
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_video_info(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")
    info = {
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def _np(x) -> np.ndarray:
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def draw_detections(img: np.ndarray, dets: list[Detection], vis_conf: float) -> np.ndarray:
    for det in dets:
        x1, y1, x2, y2 = map(int, det.bbox)
        high = det.conf >= vis_conf
        color = (0, 200, 255) if high else (160, 160, 160)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2 if high else 1)
        if high:
            cv2.putText(img, f"{det.class_name} {det.conf:.2f}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        fx, fy = det.foot_point
        cv2.circle(img, (int(fx), int(fy)), 4 if high else 2, (0, 255, 0), -1)
    return img


def run_detection(
    model,
    video_path: Path,
    out_video_path: Path | None,
    cfg: dict,
    video_info: dict,
    timing: dict | None = None,
) -> dict[int, list[Detection]]:
    """Chạy detector trên video. `cfg["batch"]` > 1 gom nhiều frame cho một lần predict (nhanh hơn trên GPU).

    `timing` (dict, tuỳ chọn) được điền: predict_s (thời gian model), other_s (đọc/giải mã + hậu xử lý + ghi video)."""
    width, height, fps = video_info["width"], video_info["height"], video_info["fps"]
    max_frames = cfg.get("max_frames")
    total = min(max_frames or video_info["total_frames"], video_info["total_frames"] or 10**9)
    batch = max(1, int(cfg.get("batch") or 1))

    cap = cv2.VideoCapture(str(video_path))
    writer = None
    if out_video_path is not None:
        writer = cv2.VideoWriter(
            str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    all_detections: dict[int, list[Detection]] = {}
    pbar = tqdm(total=total, desc="Detecting", unit="frame")
    t_pred = 0.0
    t_start = time.time()

    def handle(frame_id: int, frame: np.ndarray, results) -> None:
        frame_dets: list[Detection] = []
        boxes = results.boxes
        if boxes is not None and len(boxes):
            xyxy = _np(boxes.xyxy).astype(np.float32)
            confs = _np(boxes.conf).astype(np.float32)
            clss = _np(boxes.cls).astype(np.int32)
            # clip vào khung ảnh
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
            for i, (b, c, k) in enumerate(zip(xyxy, confs, clss, strict=True)):
                frame_dets.append(Detection(
                    frame_id=frame_id,
                    bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    conf=float(c),
                    class_id=int(k),
                    class_name=str(model.names[int(k)]),
                    det_id=i,
                ))
        all_detections[frame_id] = frame_dets

        if writer is not None:
            vis = draw_detections(frame.copy(), frame_dets, cfg["vis_conf"])
            n_high = sum(d.conf >= cfg["vis_conf"] for d in frame_dets)
            cv2.putText(
                vis, f"Frame {frame_id} | Dets: {len(frame_dets)} (>= {cfg['vis_conf']}: {n_high})",
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA,
            )
            writer.write(vis)
        pbar.update(1)

    def flush(buf: list) -> None:
        nonlocal t_pred
        if not buf:
            return
        t0 = time.time()
        res = model.predict(
            source=buf[0][1] if len(buf) == 1 else [f for _, f in buf],
            conf=cfg["conf"],
            iou=cfg["iou"],
            imgsz=cfg["imgsz"],
            half=cfg["half"],
            device=cfg["device"],
            classes=cfg["classes"],
            verbose=False,
        )
        t_pred += time.time() - t0
        for (fid, fr), r in zip(buf, res, strict=True):
            handle(fid, fr, r)
        buf.clear()

    frame_id = 0
    buf: list = []
    while True:
        ret, frame = cap.read()
        if not ret or (max_frames and frame_id >= max_frames):
            break
        buf.append((frame_id, frame))
        if len(buf) >= batch:
            flush(buf)
        frame_id += 1
    flush(buf)

    pbar.close()
    cap.release()
    if writer is not None:
        writer.release()
    if timing is not None:
        total_s = time.time() - t_start
        timing.update(predict_s=round(t_pred, 3), other_s=round(total_s - t_pred, 3), total_s=round(total_s, 3),
                      frames=len(all_detections), batch=batch)
    return all_detections


def save_sample_frame(video_path: Path, all_detections: dict, sample_id: int,
                      out_path: Path, vis_conf: float) -> None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_id)
    ok, sample = cap.read()
    cap.release()
    if not ok:
        print(f"⚠️  Không đọc được frame {sample_id} để lưu preview.")
        return
    draw_detections(sample, all_detections.get(sample_id, []), vis_conf)
    cv2.imwrite(str(out_path), sample)
    print(f"🖼️  Preview frame {sample_id} -> {out_path}")


def conf_histogram(all_detections: dict[int, list[Detection]]) -> dict[str, int]:
    confs = np.array([d.conf for v in all_detections.values() for d in v], dtype=np.float32)
    edges = [0.0, 0.1, 0.25, 0.5, 0.7, 1.01]
    hist, _ = np.histogram(confs, bins=edges)
    return {f"[{edges[i]:.2f},{min(edges[i + 1], 1.0):.2f})": int(n) for i, n in enumerate(hist)}


# ════════════════════════════════════════════════════
# Config
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Step 1 - Player detection v2 (schema 2.0)")
    p.add_argument("--config", type=Path, default=None, help="YAML config (vd configs/step1.yaml)")
    p.add_argument("--model", required=True, type=Path, help="Đường dẫn trọng số YOLO (.pt)")
    p.add_argument("--video", required=True, type=Path, help="Video đầu vào")
    p.add_argument("--outdir", type=Path, default=None, help="Mặc định outputs/<video>/step1")
    p.add_argument("--conf", type=float, default=None, help="Khuyến nghị 0.1–0.25 cho tracking")
    p.add_argument("--iou", type=float, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--no-half", dest="half", action="store_false", default=None,
                   help="Tắt FP16 (mặc định bật nếu chạy GPU)")
    p.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    p.add_argument("--classes", nargs="*", type=int, default=None,
                   help="class_id cần giữ (index theo model.names). Bỏ trống = tất cả.")
    p.add_argument("--batch", type=int, default=None, help="Số frame mỗi lần predict (mặc định 1)")
    p.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame để test nhanh")
    p.add_argument("--sample-frame", type=int, default=None, help="Frame id để xuất ảnh preview")
    p.add_argument("--no-video", dest="save_video", action="store_false", default=None,
                   help="Không xuất video visualize (nhanh hơn)")
    p.add_argument("--vis-conf", type=float, default=None)
    p.add_argument("--format", choices=["parquet", "pkl"], default=None)
    return p


def resolve_config(args: argparse.Namespace) -> dict:
    """DEFAULTS < YAML < CLI."""
    cfg = dict(DEFAULTS)
    if args.config is not None:
        cfg.update(yaml.safe_load(args.config.read_text(encoding="utf-8")) or {})
    for k, v in vars(args).items():
        if k in ("config", "model", "video"):
            continue
        if v is not None:
            cfg[k] = v
    if cfg.get("classes") == []:
        cfg["classes"] = None
    if not 0.0 < cfg["conf"] <= 1.0:
        sys.exit(f"❌ conf={cfg['conf']} không hợp lệ")
    if cfg["conf"] > 0.25:
        print(f"⚠️  conf={cfg['conf']} > 0.25: tracker sẽ thiếu detection conf thấp (tầng 2 ByteTrack).")
    return cfg


# ════════════════════════════════════════════════════
# Main
def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)

    if not args.model.exists():
        sys.exit(f"❌ Không tìm thấy model: {args.model}")
    if not args.video.exists():
        sys.exit(f"❌ Không tìm thấy video: {args.video}")

    outdir = Path(cfg["outdir"]) if cfg["outdir"] else Path("outputs") / args.video.stem / "step1"
    outdir.mkdir(parents=True, exist_ok=True)
    out_det = outdir / f"detections_v2.{cfg['format']}"
    out_video = outdir / "step1_output.mp4" if cfg["save_video"] else None
    out_preview = outdir / "step1_sample_frame.jpg"

    from ultralytics import YOLO  # import trễ để --help / test không cần ultralytics

    device = pick_device(cfg["device"])
    cfg["device"] = device
    cfg["half"] = bool(cfg["half"]) and device == "cuda"  # FP16 không ổn định trên CPU

    print(f"🖥️  Device: {device} | half={cfg['half']}")
    print(f"📦 Loading model: {args.model}")
    model = YOLO(str(args.model))
    model.to(device)

    print("📋 Class names trong model:")
    for idx, name in model.names.items():
        print(f"   [{idx}] {name}")

    video_info = get_video_info(args.video)
    duration_min = video_info["total_frames"] / max(video_info["fps"], 1e-6) / 60
    print(f"📹 {video_info['width']}x{video_info['height']} | "
          f"{video_info['fps']:.1f} fps | {video_info['total_frames']} frames | "
          f"{duration_min:.1f} phút")
    print(f"✅ Config: {cfg}")

    t0 = time.time()
    timing: dict = {}
    all_detections = run_detection(model, args.video, out_video, cfg, video_info, timing)
    elapsed = time.time() - t0

    total_dets = sum(len(v) for v in all_detections.values())
    n_frames = len(all_detections)
    hist = conf_histogram(all_detections)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "video": str(args.video),
        "video_info": video_info,
        "model": str(args.model),
        "class_names": {int(k): v for k, v in model.names.items()},
        "config": cfg,
        "n_frames": n_frames,
        "frame_id_base": 0,
        "bbox_format": "xyxy_pixel_float",
        "conf_histogram": hist,
        "elapsed_sec": round(elapsed, 2),
        "timing": timing,
    }
    save_detections(all_detections, out_det, meta)

    print("✅ Done!")
    print(f"   Frames processed  : {n_frames}")
    print(f"   Total detections  : {total_dets}  ({total_dets / max(n_frames, 1):.1f} dets/frame)")
    print(f"   Conf histogram    : {hist}")
    print(f"   Total time        : {elapsed:.1f}s  ({n_frames / max(elapsed, 1e-6):.2f} FPS)")
    print(f"   Detections        : {out_det}  ({out_det.stat().st_size / 1e6:.2f} MB)")
    if out_video:
        print(f"   Video output      : {out_video}")
    print("   Bước sau load bằng:")
    print("     from soccer_tracking.io import load_detections")
    print(f'     dets_by_frame, meta = load_detections("{out_det}")')

    save_sample_frame(args.video, all_detections, cfg["sample_frame"], out_preview, cfg["vis_conf"])


if __name__ == "__main__":
    main()
