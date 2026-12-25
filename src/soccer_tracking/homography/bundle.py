"""Tinh chỉnh chung H của một shot theo vạch trắng ở NHIỀU frame ("bundle" một hiệu chỉnh cho cả shot).

Vấn đề: H neo ở một frame (click hoặc khớp từ cầu thủ) chỉ được ràng buộc bởi vùng nhỏ của sân nhìn thấy ở frame đó;
GMC sau đó mang sai số này đi khắp sân nên khi camera quay sang vùng khác, sai số tăng tới vài mét.
Vạch trắng thấy ở các frame khác nhau của cùng shot phủ nhiều vùng sân hơn một frame ⇒ ràng buộc tốt hơn.

Mô hình: H_t (ảnh -> sân) = H_0 · M_t, M_t là chuyển động camera (GMC, giữ cố định). Sai số của H_0 là chung cho mọi
frame, nên chỉ cần MỘT hiệu chỉnh D (8 tham số, đặt ở phía toạ độ sân):

    H_t'^{-1} = H_t^{-1} · M,   M = N⁻¹ · D · N        (sân -> ảnh)

D được chọn để khoảng cách từ vạch template (chiếu bằng H_t') tới vạch thật ở các frame mẫu là nhỏ nhất
(Levenberg–Marquardt, trọng số Huber, thô -> mịn). Chỉ dùng numpy + cv2 (không cần scipy).
Yêu cầu: H_t phải sinh bằng GMC THUẦN (không tái neo theo vạch giữa chừng), để H_t = H_0 · M_t đúng.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import normalize_h
from .lines import LineMap, _lookup, _project, _scaled, _visible, line_residual
from .pitch import PitchTemplate


@dataclass
class BundleConfig:
    sample_every: int = 10          # lấy 1 frame mẫu mỗi N frame của shot (dùng ở nơi gọi)
    max_samples: int = 40
    step_m: float = 0.5             # khoảng cách lấy mẫu điểm trên vạch template
    schedule: tuple = (30.0, 12.0, 6.0)   # d_max (pixel gốc), thô -> mịn
    max_iter: int = 25
    min_visible: int = 30           # số điểm template tối thiểu trong khung để frame được dùng
    max_shift_m: float = 8.0        # bác kết quả nếu dịch tâm sân quá mức này (khớp nhầm vạch)
    accept_gain_px: float = 0.15    # chỉ nhận nếu median residual giảm ít nhất chừng này


def _huber(r: np.ndarray, c: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= c, r * r, 2 * c * a - c * c)


def levenberg_marquardt(fun, p0, huber_c: float, max_iter: int = 25, fd: float = 1e-4,
                        lam0: float = 1e-2) -> tuple[np.ndarray, float]:
    """LM tối thiểu hoá Σ huber(fun(p)) (IRLS), Jacobian bằng sai phân hữu hạn."""
    p = np.asarray(p0, float).copy()
    r = fun(p)
    cost = float(_huber(r, huber_c).sum())
    lam = lam0
    for _ in range(max_iter):
        J = np.empty((len(r), len(p)))
        for k in range(len(p)):
            q = p.copy()
            q[k] += fd
            J[:, k] = (fun(q) - r) / fd
        w = np.where(np.abs(r) <= huber_c, 1.0, huber_c / np.maximum(np.abs(r), 1e-9))
        JTJ = J.T @ (J * w[:, None])
        g = J.T @ (w * r)
        improved, step = False, np.zeros_like(p)
        for _ in range(8):
            try:
                step = np.linalg.solve(JTJ + lam * np.diag(np.maximum(np.diag(JTJ), 1e-9)), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            r2 = fun(p + step)
            c2 = float(_huber(r2, huber_c).sum())
            if c2 < cost:
                p, r, cost, lam, improved = p + step, r2, c2, max(lam / 3, 1e-7), True
                break
            lam *= 4
        if not improved or np.linalg.norm(step) < 1e-7:
            break
    return p, cost


def _norm(pitch: PitchTemplate):
    c = np.array([pitch.length / 2, pitch.width / 2])
    N = np.array([[1 / 50, 0, -c[0] / 50], [0, 1 / 50, -c[1] / 50], [0, 0, 1]])
    return N, np.linalg.inv(N)


def _D(p: np.ndarray) -> np.ndarray:
    return np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6], p[7], 1.0]])


def bundle_refine(H_by_frame: dict[int, np.ndarray], lines: dict[int, LineMap], pitch: PitchTemplate | None = None,
                  cfg: BundleConfig | None = None) -> tuple[np.ndarray | None, dict]:
    """Tìm hiệu chỉnh chung M (3x3, toạ độ sân mét) cho một shot. M=None nếu không nhận kết quả.

    H_by_frame: {frame: H ảnh->sân} (GMC thuần) của các frame có trong `lines`. Dùng `apply_correction` để áp M.
    """
    cfg = cfg or BundleConfig()
    pitch = pitch or PitchTemplate()
    xy_all = pitch.sample_points(cfg.step_m)
    N, Ninv = _norm(pitch)
    frames = sorted(f for f in lines if f in H_by_frame and np.all(np.isfinite(H_by_frame[f])))
    if len(frames) > cfg.max_samples:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, cfg.max_samples).round().astype(int)]
    items = []
    for f in frames:
        lm, Hf = lines[f], H_by_frame[f]
        try:
            Hm2i = _scaled(Hf, lm.scale)
        except np.linalg.LinAlgError:
            continue
        uv, ok = _project(Hm2i, xy_all)
        vis = _visible(lm, uv, ok)
        if vis.sum() >= cfg.min_visible:
            items.append((lm, Hm2i, xy_all[vis], Hf))
    if len(items) < 2:
        return None, {"ok": False, "reason": "quá ít frame có vạch", "n_frames": len(items)}
    before = float(np.nanmedian([line_residual(Hf, lm, pitch)["median_px"] for lm, _, _, Hf in items]))

    def run(p0, d_max_px):
        def fun(p):
            M = Ninv @ _D(p) @ N
            out = []
            for lm, Hm2i, pts, _ in items:
                uv, ok = _project(Hm2i @ M, pts)
                r = _lookup(lm.dist, uv, d_max_px * lm.scale) / lm.scale
                r[~ok] = d_max_px
                out.append(r)
            return np.concatenate(out)
        return levenberg_marquardt(fun, p0, huber_c=2.0, max_iter=cfg.max_iter)

    p = np.zeros(8)
    for d_max in cfg.schedule:
        p, _ = run(p, d_max)
    M = Ninv @ _D(p) @ N
    c0 = np.array([pitch.length / 2, pitch.width / 2])
    c1 = M @ np.r_[c0, 1.0]
    shift = float(np.linalg.norm(c1[:2] / c1[2] - c0)) if abs(c1[2]) > 1e-9 else float("inf")
    after = float(np.nanmedian([line_residual(apply_correction(Hf, M), lm, pitch)["median_px"]
                                for lm, _, _, Hf in items]))
    ok = shift <= cfg.max_shift_m and np.isfinite(after) and after <= before - cfg.accept_gain_px
    info = {"ok": bool(ok), "n_frames": len(items), "before_px": round(before, 3), "after_px": round(after, 3),
            "shift_m": round(shift, 3)}
    return (M if ok else None), info


def apply_correction(H: np.ndarray, M: np.ndarray) -> np.ndarray:
    """H' (ảnh -> sân) từ H và hiệu chỉnh M trả về bởi `bundle_refine`:  H'^{-1} = H^{-1} · M."""
    return normalize_h(np.linalg.inv(np.linalg.inv(H) @ M))


def refine_shot(H_out: np.ndarray, start: int, end: int, get_frame, boxes_by_frame: dict | None = None,
                pitch: PitchTemplate | None = None, cfg: BundleConfig | None = None, line_scale: float = 0.5) -> dict:
    """Áp `bundle_refine` cho shot [start, end] của H_out (n,3,3, sửa tại chỗ). `get_frame(t)` trả frame BGR gốc."""
    cfg = cfg or BundleConfig()
    pitch = pitch or PitchTemplate()
    boxes_by_frame = boxes_by_frame or {}
    lines = {}
    for t in range(start, end + 1, max(1, cfg.sample_every)):
        if np.all(np.isfinite(H_out[t])):
            fr = get_frame(t)
            if fr is not None:
                lines[t] = LineMap.from_frame(fr, line_scale, boxes_by_frame.get(t))
    M, info = bundle_refine({t: H_out[t] for t in lines}, lines, pitch, cfg)
    if M is not None:
        for t in range(start, end + 1):
            if np.all(np.isfinite(H_out[t])):
                H_out[t] = apply_correction(H_out[t], M)
    return info
