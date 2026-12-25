import json

import cv2
import numpy as np
import pytest

from soccer_tracking.homography import geometry as G
from soccer_tracking.homography.pitch import Minimap, PitchTemplate, draw_template_on_frame
from soccer_tracking.homography.shots import load_shots, new_shots, put_anchor, save_shots

from .synth_pitch import make_video

PITCH = PitchTemplate()


def proj_err_m(H, H_gt, size=(960, 540)):
    """Sai số (m) giữa 2 H trên lưới điểm phần dưới ảnh (vùng có sân)."""
    w, h = size
    uu, vv = np.meshgrid(np.linspace(0, w, 9), np.linspace(h * 0.35, h, 6))
    uv = np.c_[uu.ravel(), vv.ravel()]
    return np.linalg.norm(G.pixel2meter(uv, H) - G.pixel2meter(uv, H_gt), axis=1)


# ───────────── pitch / geometry ─────────────
def test_pitch_landmarks():
    lm = PITCH.landmarks
    assert lm["pa_r_top"] == pytest.approx((88.5, 34 - 20.16))
    assert lm["ga_l_bottom"] == pytest.approx((5.5, 34 + 9.16))
    assert lm["arc_l_top"][1] == pytest.approx(34 - np.sqrt(9.15**2 - 5.5**2))
    assert len(PITCH.names) == len(set(PITCH.names)) == 37
    assert PITCH.contains([[0, 0], [105, 68], [-3, 10]], margin=2).tolist() == [True, True, False]


def test_minimap_draw():
    mm = Minimap(scale=5)
    img = mm.base()
    assert img.shape[:2] == (mm.size[1], mm.size[0])
    mm.draw_points(img, [[52.5, 34], [np.nan, 1]], team_ids=[0, 1], labels=[7, 9])
    mm.draw_trajectories(img, {1: np.c_[np.linspace(10, 50, 20), np.linspace(10, 30, 20)]})
    assert np.allclose(mm.to_m(mm.to_px([[10, 20]])), [[10, 20]])


def test_dlt_matches_cv2_and_roundtrip():
    rng = np.random.default_rng(0)
    H_true = np.array([[0.05, 0.01, -10], [0.002, 0.12, -30], [1e-5, 8e-4, 1]])
    uv = rng.uniform([0, 300], [1920, 1080], (12, 2))
    xy = G.apply_h(H_true, uv)
    H_dlt = G.dlt_homography(uv, xy)
    H_cv, inl = G.estimate_homography(uv, xy)
    assert np.allclose(H_dlt, H_true, rtol=1e-6, atol=1e-9)
    assert np.allclose(H_cv, H_true, rtol=1e-5, atol=1e-8) and inl.all()
    assert np.allclose(G.meter2pixel(G.pixel2meter(uv, H_true), H_true), uv)


def test_ransac_rejects_outlier_and_degeneracy():
    rng = np.random.default_rng(1)
    H_true = np.array([[0.05, 0.01, -10], [0.002, 0.12, -30], [1e-5, 8e-4, 1]])
    uv = rng.uniform([0, 300], [1920, 1080], (10, 2))
    xy = G.apply_h(H_true, uv)
    xy[3] += [8, -6]                                   # click nhầm landmark
    H, inl = G.estimate_homography(uv, xy, ransac_thresh_m=1.0)
    assert not inl[3] and inl.sum() == 9
    assert G.reprojection_errors(H, uv[inl], xy[inl])[0].max() < 1e-4
    rep = G.degeneracy_report(uv[:4], [[0, 0], [10, 0], [20, 0], [30, 0.1]])
    assert rep["warnings"]


# ───────────── calibration + dynamic + project + eval (video tổng hợp) ─────────────
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    video = d / "synth.mp4"
    H_gt, boxes = make_video(video, n=40)
    return d, video, H_gt, boxes


def _click(H_gt0, noise_px, rng, names=("half_top", "pa_r_top", "pa_r_bottom", "cc_bottom", "ga_r_top",
                                         "pa_r_top_goal", "corner_tr", "half_bottom")):
    pts = []
    for n in names:
        uv = G.meter2pixel(PITCH.landmarks[n], H_gt0)[0] + rng.normal(0, noise_px, 2)
        if 0 <= uv[0] < 960 and 0 <= uv[1] < 540:
            pts.append({"name": n, "u": float(uv[0]), "v": float(uv[1])})
    return pts


def test_calibration_and_refine(synth):
    from soccer_tracking.homography.calibrate import check_image, fit_anchor

    d, video, H_gt, _ = synth
    frame = cv2.VideoCapture(str(video)).read()[1]
    pts = _click(H_gt[0], noise_px=2.5, rng=np.random.default_rng(3))
    assert len(pts) >= 5
    H_raw, _, st_raw = fit_anchor(frame, pts, PITCH, {}, refine=False)
    H_ref, _, st_ref = fit_anchor(frame, pts, PITCH, {}, refine=True)
    e_raw, e_ref = proj_err_m(H_raw, H_gt[0]).mean(), proj_err_m(H_ref, H_gt[0]).mean()
    assert e_raw < 1.5
    assert st_ref["refined"] and e_ref < e_raw and e_ref < 0.4, (e_raw, e_ref)
    img = check_image(frame, H_ref, PITCH, pts)
    assert img.shape[0] == frame.shape[0]


def test_dynamic_project_eval(synth, tmp_path):
    from soccer_tracking.homography import dynamic
    from soccer_tracking.homography.evaluate import evaluate, summary
    from soccer_tracking.homography.project import add_pitch_coords
    from soccer_tracking.io import save_detections
    from soccer_tracking.types import Detection

    d, video, H_gt, boxes = synth
    n = len(H_gt)
    shots = new_shots(str(video), (960, 540), n, 25.0)
    put_anchor(shots, 0, H_gt[0], [], {})
    sp = save_shots(shots, tmp_path / "H_shots.json")
    assert load_shots(sp)["shots"][0]["anchors"][0]["H"].shape == (3, 3)

    dets = {t: [Detection(t, tuple(b), 0.9, 2, "player", i) for i, b in enumerate(boxes[t])] for t in range(n)}
    det_p = save_detections(dets, tmp_path / "detections_v2.parquet")
    cfg = {"gmc": {"method": "orb", "scale": 1.0, "min_inliers": 30}, "drift": {"check_every": 5}}
    H, info = dynamic.run(video, sp, cfg, det_p)
    err = np.array([proj_err_m(H[t], H_gt[t]).mean() for t in range(n)])
    assert np.all(np.isfinite(err)) and err.max() < 0.6, err.round(2)
    assert info[0]["status"] == "anchor" and {r["status"] for r in info[1:]} <= {"tracked", "reanchored", "held"}
    p_npy, p_json = dynamic.save(H, info, tmp_path, {"x": 1})
    assert json.loads(p_json.read_text(encoding="utf-8"))["frames"][5]["frame"] == 5

    # Task 2.5: foot point -> mét, đúng vị trí cầu thủ thật (sai số < 1 m)
    from soccer_tracking.io import load_detections
    df, _ = load_detections(det_p, as_dataframe=True)
    df = add_pitch_coords(df, H, PITCH)
    gt_xy = np.vstack([G.pixel2meter(np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]], H_gt[t]) for t, b in enumerate(boxes)])
    assert np.nanmax(np.linalg.norm(df[["X_m", "Y_m"]].to_numpy() - gt_xy, axis=1)) < 1.0
    assert df["in_pitch"].mean() > 0.95

    # Task 2.6: GT landmark (chiếu từ H_gt) -> reprojection error nhỏ
    gt = []
    for t in range(0, n, 5):
        for name in ("pa_r_top", "half_bottom", "pspot_r", "ga_r_bottom"):
            uv = G.meter2pixel(PITCH.landmarks[name], H_gt[t])[0]
            if 0 <= uv[0] < 960 and 0 <= uv[1] < 540:
                gt.append({"frame": t, "name": name, "u": uv[0], "v": uv[1]})
    res = evaluate(gt, H, PITCH)
    s = summary(res)
    assert s["n_points"] >= 20 and s["max_m"] < 0.8 and s["median_px"] < 4


def test_clicker_logic():
    from soccer_tracking.homography.clicker import Clicker

    from .synth_pitch import camera_H

    H_true = np.linalg.inv(camera_H((60, 30), f=700))
    frame = np.zeros((540, 960, 3), np.uint8)
    c = Clicker(frame, PITCH, max_width=1400)
    for name in ("half_top", "cc_bottom", "pa_r_top", "center", "pspot_r"):
        i = PITCH.names.index(name)
        px = c.lm_px[i]
        c.on_mouse(cv2.EVENT_LBUTTONDOWN, int(px[0]) + c.fw, int(px[1]) + (c.fh - c.mh) // 2)
        assert c.sel == i
        uv = G.meter2pixel(PITCH.landmarks[name], H_true)[0] * c.fs
        c.on_mouse(cv2.EVENT_LBUTTONDOWN, int(round(uv[0])), int(round(uv[1])))
    assert len(c.points) == 5 and c.H is not None
    assert c.render().shape[0] == c.fh
    c.on_key(ord("u"))
    assert len(c.points) == 4
    c.on_key(13)
    assert c.done and [p["name"] for p in c.result()] == ["half_top", "cc_bottom", "pa_r_top", "center"]
    assert draw_template_on_frame(frame, c.H).shape == frame.shape
