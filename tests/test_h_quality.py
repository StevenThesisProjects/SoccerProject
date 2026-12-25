"""Cổng chất lượng H, tinh chỉnh bundle theo vạch và window_anchor (dữ liệu tổng hợp, không cần ảnh thật)."""

import cv2
import numpy as np
import pandas as pd

from soccer_tracking.gsr.format import PITCH_KEYS, ours_to_sn
from soccer_tracking.gsr.prepare import window_anchor
from soccer_tracking.homography.bundle import apply_correction, bundle_refine
from soccer_tracking.homography.geometry import normalize_h
from soccer_tracking.homography.lines import LineMap
from soccer_tracking.homography.pitch import PitchTemplate
from soccer_tracking.homography.quality import (
    GateConfig,
    apply_gate,
    gate_sequence,
    load_gate,
    metres_per_pixel,
    save_gate,
)

SIZE = (1920, 1080)


def _camera(tx: float) -> np.ndarray:
    """Ma trận sân (z=0) -> ảnh của camera đặt sau đường biên, nhìn về (tx, 30)."""
    C = np.array([52.5, -30.0, 22.0])
    f = np.array([tx, 30.0, 0.0]) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    R = np.vstack([r, np.cross(f, r), f])
    K = np.array([[1800.0, 0, 960], [0, 1800.0, 540], [0, 0, 1]])
    return (K @ np.hstack([R, (-R @ C)[:, None]]))[:, [0, 1, 3]]


def _proj(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def test_gate_geometry_flags_bad_h():
    good = normalize_h(np.linalg.inv(_camera(52.5)))
    behind = good.copy()
    behind[2, :] *= -1                      # mẫu số âm: điểm nằm sau mặt phẳng ảnh
    far = normalize_h(np.diag([30.0, 30.0, 1.0]) @ good)    # chiếu ra rất xa khỏi sân
    H = np.stack([good, behind, far, np.full((3, 3), np.nan)])
    g = gate_sequence(H, SIZE, None, GateConfig())
    assert g.reason == ["ok", "behind", "range", "nan"]
    assert g.valid.tolist() == [True, False, False, False]
    assert apply_gate(H, g)[0, 0, 0] == good[0, 0] and np.isnan(apply_gate(H, g)[1]).all()


def test_gate_line_residual_and_hold(tmp_path):
    H = np.repeat(normalize_h(np.linalg.inv(_camera(52.5)))[None], 50, axis=0)
    line_m = np.full(50, np.nan)
    line_m[0], line_m[10], line_m[40] = 0.1, 0.9, 0.1       # tốt -> hỏng -> (giữ tối đa max_age) -> tốt
    cfg = GateConfig(max_age=15)
    g = gate_sequence(H, SIZE, line_m, cfg)
    assert g.valid[0] and g.valid[9]                         # giữ số đo tốt từ frame 0
    assert not g.valid[10] and g.reason[10] == "line" and not g.valid[24]
    assert g.valid[26] and g.conf[26] == 1.0                 # số đo hỏng quá cũ (>15 frame) -> chưa có bằng chứng
    assert g.valid[40] and g.conf[10] == 0.0
    save_gate(tmp_path / "g.npz", g)
    g2 = load_gate(tmp_path / "g.npz")
    assert g2.valid.tolist() == g.valid.tolist() and g2.reason == g.reason


def test_metres_per_pixel_scales_with_distance():
    near = normalize_h(np.linalg.inv(_camera(52.5)))
    far = normalize_h(np.linalg.inv(_camera(52.5)) @ np.diag([0.25, 0.25, 1.0]))   # ảnh thu nhỏ 4 lần
    assert 0.0 < metres_per_pixel(near, SIZE) < metres_per_pixel(far, SIZE)


def test_bundle_recovers_shared_calibration_error():
    pt = PitchTemplate(105.0, 68.0)
    s = 0.5
    pts = pt.sample_points(0.25)
    err = np.array([[1, 0.002, 1.5], [0.001, 1.003, -1.0], [0, 0, 1]])
    lines, Hs, truth = {}, {}, {}
    for i, tx in enumerate(np.linspace(25, 80, 8)):
        P = _camera(tx)
        uv3 = np.c_[pts, np.ones(len(pts))] @ P.T
        uv = uv3[uv3[:, 2] > 0, :2] / uv3[uv3[:, 2] > 0, 2:3]
        m = np.zeros((1080, 1920), np.uint8)
        for u, v in uv:
            if 0 <= u < 1920 and 0 <= v < 1080:
                cv2.circle(m, (int(u), int(v)), 2, 255, -1)
        ms = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        lines[i] = LineMap(ms, np.full_like(ms, 255), cv2.distanceTransform(255 - ms, cv2.DIST_L2, 5), s)
        truth[i] = normalize_h(np.linalg.inv(P))
        Hs[i] = normalize_h(np.linalg.inv(P @ err))
    M, info = bundle_refine(Hs, lines, pt)
    assert info["ok"] and info["after_px"] < 0.2 * info["before_px"]
    q = np.array([[960.0, 800.0], [500.0, 700.0], [1500.0, 900.0]])
    for i in (0, 4, 7):
        before = np.linalg.norm(_proj(Hs[i], q) - _proj(truth[i], q), axis=1).max()
        after = np.linalg.norm(_proj(apply_correction(Hs[i], M), q) - _proj(truth[i], q), axis=1).max()
        assert before > 1.0 and after < 0.3


def test_window_anchor_uses_many_frames():
    """H neo sai (sai số phối cảnh chung) -> khớp lại bằng điểm GT của nhiều frame đầu shot."""
    rng = np.random.default_rng(1)
    n = 40
    shift = np.array([[1, 0, 8.0], [0, 1, 0], [0, 0, 1]])        # camera tịnh tiến ảnh 8 px/frame (M_t)
    Ha_true = normalize_h(np.linalg.inv(_camera(40.0)))
    err = np.array([[1, 0.003, 1.2], [0.0015, 1.004, -0.8], [0, 0, 1]])
    H_true = np.array([normalize_h(Ha_true @ np.linalg.matrix_power(shift, t)) for t in range(n)])
    H_out = np.array([normalize_h(err @ h) for h in H_true])      # H_a' = err·H_a, vẫn đúng chuyển động
    # 14 cầu thủ trong vùng sân nhìn thấy, GT ở toạ độ SoccerNet
    rows = []
    for t in range(n):
        for _ in range(14):
            xy = np.array([25 + 40 * rng.random(), 8 + 50 * rng.random()])
            Hi = np.linalg.inv(H_true[t])
            uv = _proj(Hi, xy[None])[0]
            x1, x2, y2 = uv[0] - 12, uv[0] + 12, uv[1]
            pit = _proj(H_true[t], np.array([[x1, y2], [uv[0], y2], [x2, y2]]))
            sn = ours_to_sn(pit)
            rows.append({"frame_id": t, "role": "player", "x1": x1, "x2": x2, "y2": y2,
                         **dict(zip(PITCH_KEYS, sn.ravel(), strict=True))})
    obj = pd.DataFrame(rows)
    q = np.array([[900.0, 800.0], [400.0, 700.0], [1500.0, 950.0]])
    before = max(np.linalg.norm(_proj(H_out[t], q) - _proj(H_true[t], q), axis=1).max() for t in (0, 20, 39))
    rep = window_anchor(H_out, 0, n - 1, 0, obj, window=30)
    after = max(np.linalg.norm(_proj(H_out[t], q) - _proj(H_true[t], q), axis=1).max() for t in (0, 20, 39))
    assert rep["ok"] and before > 1.0 and after < 0.05


def test_apply_h_gate_from_file(tmp_path):
    """tracking.run.apply_h_gate: frame bị loại -> H = NaN (tracker lùi về pixel); không có file -> giữ nguyên."""
    from soccer_tracking.tracking.run import apply_h_gate

    H = np.repeat(normalize_h(np.linalg.inv(_camera(52.5)))[None], 6, axis=0)
    line_m = np.array([0.1, 0.1, 0.9, np.nan, np.nan, np.nan])
    g = gate_sequence(H, SIZE, line_m, GateConfig(max_age=1))
    save_gate(tmp_path / "H_gate.npz", g)
    out = apply_h_gate(H, tmp_path / "H_gate.npz")
    assert np.isfinite(out[0]).all() and np.isnan(out[2]).all()
    assert np.isfinite(out[5]).all()                      # số đo hỏng đã cũ hơn max_age -> chưa có bằng chứng
    assert np.array_equal(apply_h_gate(H, tmp_path / "missing.npz"), H)
