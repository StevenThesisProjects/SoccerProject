"""Tiện ích dùng chung cho các CLI homography."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_CONFIG = Path("configs/homography.yaml")


def load_config(path: Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def default_dir(video: Path | str) -> Path:
    return Path("outputs") / Path(video).stem / "homography"


def read_frame(video: Path | str, frame_id: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Không đọc được frame {frame_id} từ {video}")
    return f


def video_meta(video: Path | str) -> tuple[tuple[int, int], int, float]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return size, n, fps
