"""P5 - analytics: Savitzky-Golay, quỹ đạo, heatmap (dữ liệu tổng hợp)."""

import json

import numpy as np
import pandas as pd
import pytest

from soccer_tracking.analytics import signal as sg
from soccer_tracking.analytics.heatmap import density, make_heatmaps, render
from soccer_tracking.analytics.trajectory import COLUMNS, SCHEMA, build_trajectories, save_trajectories

FPS = 25.0


def _tracks(speed=5.0, n=100, tid=1, team=0, start=(20.0, 30.0), drop=()):
    f = np.array([i for i in range(n) if i not in drop])
    x = start[0] + speed * f / FPS
    return pd.DataFrame({"frame_id": f, "track_id": tid, "x1": 0, "y1": 0, "x2": 1, "y2": 1, "conf": 1.0,
                         "class_id": 2, "team_id": team, "u": 0, "v": 0, "X_m": x, "Y_m": start[1] + 0 * f,
                         "is_predicted": 0})


def test_savgol_matches_scipy():
    scipy_signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(0, 1, 80))
    for w, p, d in [(7, 2, 0), (15, 2, 1), (25, 2, 1), (11, 3, 2)]:
        ref = scipy_signal.savgol_filter(y, w, p, deriv=d, delta=0.04, mode="interp")
        np.testing.assert_allclose(sg.savgol(y, w, p, d, 0.04), ref, atol=1e-6)


def test_savgol_recovers_polynomial_derivative():
    t = np.arange(60) / FPS
    y = 3.0 * t + 0.5 * t ** 2
    d1 = sg.savgol(y, 15, 2, deriv=1, delta=1 / FPS)
    np.testing.assert_allclose(d1, 3.0 + t, atol=1e-6)


def test_interp_gaps_and_segments():
    fr = np.array([0, 1, 2, 6, 7, 40, 41])
    v = np.c_[fr.astype(float), 2.0 * fr]
    ff, vv, ii, seg = sg.interp_gaps(fr, v, max_gap=5)
    assert list(ff[:8]) == list(range(8))               # khe 3,4,5 được nội suy
    assert ii[3:6].all() and not ii[[0, 1, 2, 6, 7]].any()
    assert seg.max() == 1                                # khe 32 frame > max_gap -> đoạn mới
    np.testing.assert_allclose(vv[4], [4.0, 8.0])


def test_trajectory_schema_and_json(tmp_path):
    tr = pd.concat([_tracks(tid=1, team=0, drop=(40, 41, 42)), _tracks(tid=2, team=1, n=10)])   # track 2 quá ngắn
    traj = build_trajectories(tr, FPS)
    assert list(traj.columns[:5]) == SCHEMA
    assert set(traj.player_id) == {1}                    # track ngắn bị bỏ
    assert traj.is_interp.sum() == 3
    csv, js = save_trajectories(traj, tmp_path, FPS)
    assert list(pd.read_csv(csv).columns) == COLUMNS
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["players"]["1"]["team"] == 0 and len(d["players"]["1"]["frames"]) == len(traj)


def test_jump_removed():
    tr = _tracks()
    tr.loc[tr.frame_id == 50, "X_m"] += 30.0              # nhảy 30 m trong 1 frame
    traj = build_trajectories(tr, FPS)
    assert np.abs(traj.X_raw.diff().dropna()).max() < 1.0


def test_density_peak_and_render(tmp_path):
    xy = np.tile([[80.0, 20.0]], (200, 1))
    d = density(xy, sigma_m=2.0)
    iy, ix = np.unravel_index(d.argmax(), d.shape)
    assert abs((ix + 0.5) * 0.5 - 80.0) < 1.0 and abs((iy + 0.5) * 0.5 - 20.0) < 1.0
    assert d.max() == 1.0
    img = render(d, "t")
    assert img.ndim == 3 and img.shape[2] == 3
    traj = build_trajectories(pd.concat([_tracks(tid=1, team=0), _tracks(tid=2, team=1, start=(50.0, 40.0))]), FPS)
    files = make_heatmaps(traj, FPS, tmp_path, min_frames=10)
    assert {"all_players", "team_A", "team_B"} <= set(files) and all(p.exists() for p in files.values())
