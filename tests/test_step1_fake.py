"""Chạy run_detection với model giả + video tổng hợp (không cần GPU/ultralytics/best.pt)."""

from types import SimpleNamespace

import cv2
import numpy as np

from soccer_tracking.io import load_detections, save_detections
from soccer_tracking.step1_detect import build_parser, resolve_config, run_detection


class FakeModel:
    names = {0: "player", 1: "goalkeeper"}

    def predict(self, source, conf, **kw):
        boxes = SimpleNamespace(
            xyxy=np.array([[10, 10, 40, 90], [50, 20, 70, 60], [-5, 0, 20, 30]], np.float32),
            conf=np.array([0.9, 0.15, 0.05], np.float32),
            cls=np.array([0, 1, 0], np.float32),
        )
        keep = boxes.conf >= conf
        boxes = SimpleNamespace(xyxy=boxes.xyxy[keep], conf=boxes.conf[keep], cls=boxes.cls[keep])
        n = len(source) if isinstance(source, list) else 1     # batch: 1 kết quả cho mỗi frame
        return [SimpleNamespace(boxes=_Boxes(boxes)) for _ in range(n)]


class _Boxes:
    def __init__(self, b):
        self.xyxy, self.conf, self.cls = b.xyxy, b.conf, b.cls

    def __len__(self):
        return len(self.conf)


def _make_video(path, n=5, w=128, h=96):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for _ in range(n):
        wr.write(np.full((h, w, 3), 80, np.uint8))
    wr.release()
    return {"total_frames": n, "fps": 25.0, "width": w, "height": h}


def test_run_detection_fake(tmp_path):
    video = tmp_path / "clip.mp4"
    info = _make_video(video)
    args = build_parser().parse_args(["--model", "x.pt", "--video", str(video)])
    cfg = resolve_config(args)
    cfg.update(device="cpu", half=False)
    assert cfg["conf"] == 0.1

    dets = run_detection(FakeModel(), video, tmp_path / "vis.mp4", cfg, info)
    assert len(dets) == 5
    assert [d.conf for d in dets[0]] == [0.8999999761581421, 0.15000000596046448]  # 0.05 bị lọc
    assert all(not hasattr(d, "__dict__") for d in dets[0])  # slots, không crop

    p = save_detections(dets, tmp_path / "detections_v2.parquet", {"n_frames": 5})
    loaded, meta = load_detections(p)
    assert meta["n_detections"] == 10 and len(loaded[4]) == 2


def test_cli_override(tmp_path):
    cfgfile = tmp_path / "c.yaml"
    cfgfile.write_text("conf: 0.25\nimgsz: 640\n", encoding="utf-8")
    args = build_parser().parse_args(
        ["--config", str(cfgfile), "--model", "m", "--video", "v", "--conf", "0.15", "--no-video"])
    cfg = resolve_config(args)
    assert cfg["conf"] == 0.15 and cfg["imgsz"] == 640 and cfg["save_video"] is False


def test_run_detection_batch_matches_single(tmp_path):
    video = tmp_path / "clip.mp4"
    info = _make_video(video, n=7)
    cfg = resolve_config(build_parser().parse_args(["--model", "x.pt", "--video", str(video)]))
    cfg.update(device="cpu", half=False)
    single = run_detection(FakeModel(), video, None, {**cfg, "batch": 1}, info)
    timing: dict = {}
    batched = run_detection(FakeModel(), video, None, {**cfg, "batch": 3}, info, timing)     # 7 frame = 3 + 3 + 1
    assert list(single) == list(batched) == list(range(7))
    assert all([d.bbox for d in single[f]] == [d.bbox for d in batched[f]] for f in single)
    assert timing["frames"] == 7 and timing["batch"] == 3 and timing["predict_s"] >= 0
