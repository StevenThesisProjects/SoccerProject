"""Tạo tracker theo tên/cấu hình (configs/tracker.yaml) - để hoán đổi tracker cổ điển ↔ GNN chỉ bằng config."""

from __future__ import annotations

from pathlib import Path

import yaml

from .base import BaseTracker

DEFAULT_CONFIG = Path("configs/tracker.yaml")


def load_tracker_config(path=None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {"trackers": {}}


def resolve(cfg: dict, name: str) -> dict:
    """Lấy cấu hình tracker `name`, hỗ trợ `inherit: <tên khác>`."""
    tr = cfg.get("trackers", {})
    if name not in tr:
        raise KeyError(f"Không có tracker '{name}' trong config. Có: {list(tr)}")
    c = dict(tr[name])
    if "inherit" in c:
        base = resolve(cfg, c.pop("inherit"))
        base.update(c)
        c = base
    return c


def build_tracker(spec: dict, fps: float = 25.0) -> BaseTracker:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "bytetrack":
        from .bytetrack_ul import UltralyticsByteTrack
        return UltralyticsByteTrack(fps, **spec)
    if kind == "sort":
        from .sort import SortTracker
        return SortTracker(fps, **spec)
    if kind == "pitch":
        from .pitch_tracker import PitchTracker
        return PitchTracker(fps, **spec)
    if kind == "gnn":
        from ..gnn.tracker import GNNTracker
        return GNNTracker(fps, **spec)
    raise ValueError(f"type tracker không hỗ trợ: {kind}")
