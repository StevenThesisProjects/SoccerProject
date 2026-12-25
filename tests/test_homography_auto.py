"""Ghép H (`nbjw.fuse`), cổng chất lượng (`quality.py`), bundle và lệnh `auto`, trên dữ liệu tổng hợp có H thật."""

import json

import cv2
import numpy as np
import pytest

from soccer_tracking.homography import geometry as G
from soccer_tracking.homography import quality as Q
from soccer_tracking.homography.lines import LineMap
from soccer_tracking.homography.nbjw import fuse, sane
from soccer_tracking.homography.pitch import PitchTemplate

from .synth_pitch import camera_H, make_video, texture

SIZE = (960, 540)
PITCH = PitchTemplate()


def cam(t, n=60):
    """H thật ảnh -> sân: camera quay và zoom đều."""
    a = t / (n - 1)
    return G.normalize_h(np.linalg.inv(camera_H((62 + 18 * a, 32 - 2 * a), f=900 + 150 * a, size=SIZE)))


def shift(H, dx, dy=0.0):
    """H sai: cả sân bị dịch (dx, dy) mét."""
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ H


def err_m(H, H_gt):
    w, h = SIZE
    p = np.array([[x, y] for x in (0.2 * w, 0.5 * w, 0.8 * w) for y in (0.5 * h, 0.7 * h, 0.9 * h)])
    return float(np.linalg.norm(G.apply_h(H, p) - G.apply_h(H_gt, p), axis=1).max())


@pytest.fixture
def seq():
    n = 60
    H = np.array([cam(t, n) for t in range(n)])
    Hg = np.array([np.linalg.inv(H[0]) @ H[t] for t in range(n)])          # GMC đúng: ảnh t -> ảnh 0
    return n, H, Hg, np.zeros(n, int), {t: H[t] for t in range(0, n, 5)}


# ───────────── fuse ─────────────
def test_fuse_ignores_one_wrong_anchor(seq):
    n, H, Hg, shot, Hk = seq
    Hk[30] = shift(H[30], 15.0, 6.0)
    out, src, cnt = fuse(n, Hk, Hg, shot, *SIZE, W=25, return_counts=True)
    assert np.all(src == 1)
    assert max(err_m(out[t], H[t]) for t in range(n)) < 0.05            # neo lệch 16 m không kéo được trung vị
    assert cnt[0] == 6 and cnt[30] == 11                                # neo trong ±25 frame


def test_fuse_missing_gmc_holds_only_a_few_frames(seq):
    n, H, Hg, shot, _ = seq
    Hg[20:41] = np.nan
    out, src = fuse(n, {20: H[20]}, Hg, shot, *SIZE, W=25, hold=2)
    assert np.all(src[18:23] == 2) and np.allclose(out[22], H[20])
    assert np.all(src[23:] == 0) and np.all(np.isnan(out[23:]))         # xa hơn `hold` -> NaN, không giữ H cũ
    old, _ = fuse(n, {20: H[20]}, Hg, shot, *SIZE, W=25, hold=25)
    assert err_m(old[40], H[40]) > 2.0                                  # lý do phải giới hạn: camera đã quay đi


def test_fuse_far_anchor_and_shot_boundary(seq):
    n, H, Hg, shot, _ = seq
    out, src, cnt = fuse(n, {0: H[0]}, Hg, shot, *SIZE, W=25, return_counts=True)
    assert np.all(src[:26] == 1) and np.all(src[26:] == 3) and np.all(cnt == 1)
    assert err_m(out[59], H[59]) < 0.05                                 # GMC đúng thì neo xa vẫn đúng
    shot[30:] = 1
    out, src = fuse(n, {0: H[0]}, Hg, shot, *SIZE, W=25)
    assert np.all(src[30:] == 0) and np.all(np.isnan(out[30:]))         # không mượn neo của shot khác
    out, src = fuse(n, {}, Hg, shot, *SIZE)
    assert np.all(src == 0) and np.all(np.isnan(out))


def test_sane_rejects_bad_homography():
    assert sane(cam(0), *SIZE)
    assert not sane(None, *SIZE) and not sane(np.full((3, 3), np.nan), *SIZE)
    assert not sane(shift(cam(0), 80.0), *SIZE)


# ───────────── cổng chất lượng H ─────────────
@pytest.fixture(scope="module")
def frames():
    """Ảnh + H thật ở vài vị trí camera."""
    tex, T = texture(PITCH)
    out = {}
    for t in range(0, 60, 10):
        H = cam(t)
        out[t] = (cv2.warpPerspective(tex, np.linalg.inv(H) @ np.linalg.inv(T), SIZE), H)
    return out


def test_gate_geometry_reasons():
    n = 4
    H = np.array([cam(0)] * n)
    H[1] = np.nan
    H[2] = shift(H[2], 200.0)
    H[3] = -np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]]) @ H[3]        # mẫu số âm: điểm nằm sau camera
    g = Q.gate_sequence(H, SIZE)
    assert g.reason == ["ok", "nan", "range", "behind"]
    assert g.valid.tolist() == [True, False, False, False] and g.conf[1:].max() == 0
    out = Q.apply_gate(H, g)
    assert np.isfinite(out[0]).all() and np.isnan(out[1:]).all() and np.isfinite(H[2]).all()


def test_gate_rejects_shifted_h_by_lines(frames, tmp_path):
    ts = sorted(frames)
    get = {i: frames[t][0] for i, t in enumerate(ts)}.get
    H = np.array([frames[t][1] for t in ts])
    H[3] = shift(H[3], 2.0, 1.5)                                        # vẫn nằm trong sân, chỉ vạch mới lộ ra
    cfg = Q.GateConfig(every=1, max_age=0)
    line_m = Q.measure_lines(H, get, cfg)
    g = Q.gate_sequence(H, SIZE, line_m, cfg)
    assert g.reason[3] == "line" and not g.valid[3]
    assert g.valid[[0, 1, 2, 4, 5]].all()
    Q.save_gate(tmp_path / "H_gate.npz", g)
    b = Q.load_gate(tmp_path / "H_gate.npz")
    assert b.reason == g.reason and np.array_equal(b.valid, g.valid)


def test_gate_line_measure_expires():
    H = np.array([cam(0)] * 10)
    line_m = np.full(10, np.nan)
    line_m[0] = 5.0
    g = Q.gate_sequence(H, SIZE, line_m, Q.GateConfig(max_age=3))
    assert g.valid.tolist() == [False] * 4 + [True] * 6                 # số đo cũ quá max_age thì bỏ


# ───────────── bundle ─────────────
def test_bundle_fixes_common_offset(frames):
    from soccer_tracking.homography.bundle import apply_correction, bundle_refine
    # tỉ lệ ảnh 0.5 như configs/homography.yaml (drift.line_scale); ở tỉ lệ 1.0 trên ảnh này bundle dừng lệch ~1 m
    lines = {t: LineMap.from_frame(im, 0.5) for t, (im, _) in frames.items()}
    bad = {t: shift(H, 0.8, -0.5) for t, (_, H) in frames.items()}      # một sai số chung cho cả shot
    M, info = bundle_refine(bad, lines, PITCH)
    assert info["ok"], info
    before = np.mean([err_m(bad[t], frames[t][1]) for t in frames])
    after = np.mean([err_m(apply_correction(bad[t], M), frames[t][1]) for t in frames])
    assert after < 0.35 < 0.8 < before


def test_bundle_keeps_good_h_and_needs_two_frames(frames):
    from soccer_tracking.homography.bundle import bundle_refine
    lines = {t: LineMap.from_frame(im, 0.5) for t, (im, _) in frames.items()}
    good = {t: H for t, (_, H) in frames.items()}
    M, info = bundle_refine(good, lines, PITCH)
    assert M is None and not info["ok"]                                 # H đã đúng thì không sửa
    M, info = bundle_refine({0: good[0]}, {0: lines[0]}, PITCH)
    assert M is None and info["n_frames"] == 1


# ───────────── lệnh auto (thay NBJW bằng H thật + nhiễu) ─────────────
def test_auto_run_with_fake_nbjw(tmp_path, monkeypatch):
    from soccer_tracking.homography import auto
    video = tmp_path / "synth.mp4"
    H_gt, boxes = make_video(video, n=40)
    calls = []

    class FakeNBJW:
        def __init__(self, *a, **k):
            pass

        def calibrate(self, frame):
            t = 5 * len(calls)
            calls.append(t)
            if t == 10:
                return None, {"ok": False}                              # NBJW thất bại
            return (shift(H_gt[t], 12.0) if t == 20 else H_gt[t]), {"ok": True}   # frame 20: neo sai

    monkeypatch.setattr(auto, "NBJW", FakeNBJW)
    monkeypatch.setattr(auto, "_load_boxes", lambda p: dict(enumerate(boxes)))
    cfg = tmp_path / "h.yaml"
    cfg.write_text("gmc: {method: orb, scale: 1.0, min_inliers: 30}\nauto: {every: 5, window: 25, hold: 2}\n")
    auto.main(["--video", str(video), "--outdir", str(tmp_path), "--config", str(cfg)])
    H = np.load(tmp_path / "H_per_frame.npy")
    info = json.loads((tmp_path / "H_auto.json").read_text(encoding="utf-8"))
    assert calls == list(range(0, 40, 5)) and H.shape == (40, 3, 3)
    assert len(info["per_frame_anchors"]) == 40 and min(info["per_frame_anchors"]) >= 4
    assert set(info["per_frame_src"]) == {1}
    assert max(err_m(H[t], H_gt[t]) for t in range(40)) < 0.8
