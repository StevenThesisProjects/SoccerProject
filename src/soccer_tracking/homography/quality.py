"""Cổng chất lượng H: đánh dấu frame mà H không đáng tin, KHÔNG cần nhãn (Task 2.7).

Tracker trên mặt sân dùng H sai còn tệ hơn không dùng H (HOTA ảnh 75–79 so với SORT pixel 83.8 khi H sai). Cổng này cho
mỗi frame (a) `valid` - có nên dùng H không, (b) `conf` ∈ [0,1], dựa trên hai loại bằng chứng:

1. Hình học (rẻ, mọi frame): H hữu hạn; các điểm thăm dò ở nửa dưới ảnh (nơi có chân cầu thủ) chiếu được lên mặt sân
   (mẫu số > 0, tức nằm trước mặt phẳng ảnh) và rơi trong sân + lề `margin_m`. Bắt lỗi "điểm sau camera" (giá trị ∞).
2. Độ khớp vạch trắng (đo mỗi `every` frame, giữ giá trị gần nhất): median khoảng cách từ vạch template chiếu bằng H tới
   vạch thật. Đổi pixel -> MÉT bằng tỉ lệ mét/pixel cục bộ của H (cùng 12 px là 1.2 m ở cảnh rộng nhưng 0.2 m ở cảnh gần
   nên ngưỡng pixel không dùng chung được). Lớn => H trôi. Trên 3 video, hạng của số đo này tương quan 0.86
   (Spearman) với sai số thật so với nhãn.

Hệ cuối của nhóm (H = NBJW + GMC) KHÔNG dùng cổng này. Ngưỡng `max_line_m` được chọn trên SNGS-116/117/118, là 3 video
thuộc tập TEST, nên mọi kết quả có bật cổng chỉ để tham khảo; muốn dùng thật thì phải chọn lại ngưỡng trên valid.

Kết quả dùng trong `tracking.run` (cờ `h_gate`): frame invalid => H = NaN => tracker lùi về IoU trên pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lines import LineMap, line_residual
from .pitch import PitchTemplate


@dataclass
class GateConfig:
    length: float = 105.0
    width: float = 68.0
    margin_m: float = 50.0        # điểm thăm dò được phép lệch ra ngoài sân tối đa chừng này (khán đài, biển quảng cáo)
    probe_y: tuple = (0.45, 0.95) # các hàng thăm dò theo tỉ lệ chiều cao ảnh
    probe_n: int = 5              # số điểm mỗi hàng
    max_line_m: float = 0.4       # median line residual (mét) > ngưỡng => invalid (chọn trên 3 video TEST)
    soft_line_m: float = 0.15     # <= mức này thì conf = 1
    min_visible: int = 150        # số điểm template trong khung tối thiểu để tin số đo vạch (đồng bộ homography.yaml)
    every: int = 5                # đo vạch mỗi N frame
    line_scale: float = 0.5
    max_age: int = 30             # số đo vạch cũ hơn N frame thì bỏ (coi như chưa đo)


@dataclass
class GateResult:
    valid: np.ndarray             # (n,) bool
    conf: np.ndarray              # (n,) float
    reason: list = field(default_factory=list)       # (n,) str: ok | nan | behind | range | line
    line_m: np.ndarray | None = None                 # (n,) residual (mét) đã giữ lại (NaN = chưa đo)

    def summary(self) -> dict:
        r = np.array(self.reason)
        d = {k: int((r == k).sum()) for k in sorted(set(self.reason))}
        return {"n": int(len(r)), "valid_ratio": float(self.valid.mean()) if len(r) else 0.0, "reasons": d}


def probe_points(size: tuple[int, int], cfg: GateConfig) -> np.ndarray:
    w, h = size
    xs = np.linspace(0.05 * w, 0.95 * w, cfg.probe_n)
    return np.array([(x, y * h) for y in cfg.probe_y for x in xs], float)


def geometry_check(H: np.ndarray, probes: np.ndarray, cfg: GateConfig) -> str:
    """'ok' | 'nan' | 'behind' | 'range'."""
    if H is None or not np.all(np.isfinite(H)):
        return "nan"
    q = np.c_[probes, np.ones(len(probes))] @ H.T
    if np.any(q[:, 2] <= 1e-9):
        return "behind"
    xy = q[:, :2] / q[:, 2:3]
    m = cfg.margin_m
    if np.any(xy[:, 0] < -m) or np.any(xy[:, 0] > cfg.length + m) or np.any(xy[:, 1] < -m) \
            or np.any(xy[:, 1] > cfg.width + m):
        return "range"
    return "ok"


def metres_per_pixel(H: np.ndarray, size: tuple[int, int], y_frac: float = 0.7) -> float:
    """Tỉ lệ mét/pixel cục bộ của H tại điểm (w/2, y_frac·h) = sqrt|det J| của phép chiếu ảnh -> sân."""
    w, h = size
    u0 = np.array([w / 2, y_frac * h])

    def proj(u):
        q = H @ np.r_[u, 1.0]
        return q[:2] / q[2]
    try:
        J = np.c_[proj(u0 + [1, 0]) - proj(u0), proj(u0 + [0, 1]) - proj(u0)]
        return float(np.sqrt(abs(np.linalg.det(J))))
    except (FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError):
        return float("nan")


def measure_lines(H_all: np.ndarray, get_frame, cfg: GateConfig | None = None, boxes_by_frame: dict | None = None,
                  frames: list[int] | None = None) -> np.ndarray:
    """line median (MÉT) (n,), NaN nơi không đo được. `get_frame(t)` trả frame BGR gốc (hoặc None)."""
    cfg = cfg or GateConfig()
    pitch = PitchTemplate(cfg.length, cfg.width)
    n = len(H_all)
    out = np.full(n, np.nan)
    for t in (frames if frames is not None else range(0, n, cfg.every)):
        if not np.all(np.isfinite(H_all[t])):
            continue
        fr = get_frame(t)
        if fr is None:
            continue
        lm = LineMap.from_frame(fr, cfg.line_scale, (boxes_by_frame or {}).get(t))
        r = line_residual(H_all[t], lm, pitch)
        if r["n_visible"] >= cfg.min_visible and np.isfinite(r["median_px"]):
            out[t] = r["median_px"] * metres_per_pixel(H_all[t], (fr.shape[1], fr.shape[0]))
    return out


def gate_sequence(H_all: np.ndarray, size: tuple[int, int], line_m: np.ndarray | None = None,
                  cfg: GateConfig | None = None) -> GateResult:
    """H (n,3,3) -> GateResult. `line_m` (n,) từ `measure_lines` (NaN = chưa đo); None = chỉ dùng hình học."""
    cfg = cfg or GateConfig()
    n = len(H_all)
    probes = probe_points(size, cfg)
    reason = [geometry_check(H_all[t], probes, cfg) for t in range(n)]
    held = np.full(n, np.nan)
    if line_m is not None:
        last, age = np.nan, 10**9
        for t in range(n):
            if np.isfinite(line_m[t]):
                last, age = line_m[t], 0
            else:
                age += 1
            held[t] = last if age <= cfg.max_age else np.nan
    conf = np.ones(n)
    for t in range(n):
        if reason[t] != "ok":
            conf[t] = 0.0
            continue
        if np.isfinite(held[t]):
            conf[t] = float(np.clip(1 - (held[t] - cfg.soft_line_m) / (cfg.max_line_m - cfg.soft_line_m), 0, 1))
            if held[t] > cfg.max_line_m:
                reason[t] = "line"
    valid = np.array([r == "ok" for r in reason])
    return GateResult(valid, conf, reason, held if line_m is not None else None)


def apply_gate(H_all: np.ndarray, gate: GateResult) -> np.ndarray:
    """H với frame invalid đặt NaN (tracker sẽ lùi về pixel)."""
    out = H_all.copy()
    out[~gate.valid] = np.nan
    return out


def save_gate(path, gate: GateResult) -> None:
    """Lưu `H_gate.npz` cạnh H_per_frame.npy: valid, conf, line_m, reason."""
    np.savez_compressed(path, valid=gate.valid, conf=gate.conf, reason=np.array(gate.reason),
                        line_m=gate.line_m if gate.line_m is not None else np.full(len(gate.valid), np.nan))


def load_gate(path) -> GateResult:
    z = np.load(path, allow_pickle=False)
    return GateResult(z["valid"].astype(bool), z["conf"].astype(float), [str(r) for r in z["reason"]],
                      z["line_m"].astype(float))


def gate_from_cfg(cfg: dict | None) -> GateConfig:
    """GateConfig từ khoá `quality:` của configs/homography.yaml (bỏ qua khoá lạ)."""
    q = (cfg or {}).get("quality", {}) or {}
    ok = {k: (tuple(v) if k == "probe_y" else v) for k, v in q.items() if k in GateConfig.__dataclass_fields__}
    return GateConfig(**ok)
