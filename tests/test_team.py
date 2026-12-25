"""P4 - team classifier: đặc trưng, K-means/GMM, TeamClassifier, vote theo track (dữ liệu tổng hợp, không cần video)."""

import numpy as np
import pytest

from soccer_tracking.team import features as ft
from soccer_tracking.team.classifier import (
    CLS_GK,
    CLS_PLAYER,
    CLS_REF,
    TEAM_REFEREE,
    TEAM_UNKNOWN,
    TeamClassifier,
    TeamConfig,
)
from soccer_tracking.team.cluster import gmm, kmeans
from soccer_tracking.team.smooth import switches_per_track, vote_by_track


def _jersey(color_bgr, h=96, w=48, seed=0):
    """Ảnh người giả: nền cỏ, thân áo màu `color_bgr` ở 1/3 trên."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 140, 50)                                  # cỏ (BGR)
    img[int(h * 0.1):int(h * 0.5), int(w * 0.2):int(w * 0.8)] = color_bgr
    noise = rng.integers(-8, 8, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


RED, BLUE, YELLOW, WHITE = (30, 30, 220), (220, 60, 20), (0, 220, 230), (235, 235, 235)


def _feats(imgs):
    return np.stack([ft.crop_stats(i, (0, 0, i.shape[1], i.shape[0])) for i in imgs])


def test_grass_mask_removes_pitch():
    img = _jersey(RED)
    f = ft.crop_stats(img, (0, 0, 48, 96))
    meta = ft.select(f[None], "meta")[0]
    assert meta[0] > 100            # còn nhiều pixel áo
    h = ft.select(f[None], "hsv_hist")[0]
    assert abs(h.sum() - 1) < 1e-4
    assert abs(ft.select(f[None], "lab_hist")[0].sum() - 1) < 1e-4


def test_all_grass_is_flagged_empty():
    img = np.full((96, 48, 3), (40, 140, 50), np.uint8)
    meta = ft.select(ft.crop_stats(img, (0, 0, 48, 96))[None], "meta")[0]
    assert meta[0] < 25 and meta[1] > 0.85


def test_kmeans_and_gmm_separate_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (100, 3)), rng.normal(8, 1, (80, 3))])
    _, lab, _ = kmeans(X, 2)
    assert sorted(np.bincount(lab)) == [80, 100]
    g = gmm(X, 2)
    assert sorted(np.bincount(g.predict(X))) == [80, 100]


@pytest.mark.parametrize("feature", ["hsv_hist", "hsv_mean", "lab_mean", "lab_hist"])
def test_classifier_two_teams(feature):
    imgs = [_jersey(RED, seed=i) for i in range(30)] + [_jersey(BLUE, seed=100 + i) for i in range(30)]
    clf = TeamClassifier(TeamConfig(feature=feature, margin=0.0)).fit(_feats(imgs), np.full(60, CLS_PLAYER))
    pred = clf.predict_features(_feats(imgs), np.full(60, CLS_PLAYER))
    a, b = pred[:30], pred[30:]
    assert len(set(a)) == 1 and len(set(b)) == 1 and a[0] != b[0] and {a[0], b[0]} == {0, 1}


def test_predict_single_crop_and_roundtrip():
    imgs = [_jersey(RED, seed=i) for i in range(20)] + [_jersey(WHITE, seed=50 + i) for i in range(20)]
    clf = TeamClassifier(TeamConfig(feature="hsv_hist", margin=0.0)).fit(_feats(imgs), np.full(40, CLS_PLAYER))
    t_red, t_white = clf.predict(_jersey(RED, seed=999)), clf.predict(_jersey(WHITE, seed=998))
    assert {t_red, t_white} == {0, 1}
    clf2 = TeamClassifier.from_json(clf.to_json())
    assert clf2.predict(_jersey(RED, seed=999)) == t_red


def test_referee_gk_and_unknown_rules():
    imgs = [_jersey(RED, seed=i) for i in range(20)] + [_jersey(BLUE, seed=50 + i) for i in range(20)]
    cls = np.full(40, CLS_PLAYER)
    clf = TeamClassifier(TeamConfig(feature="hsv_hist", margin=0.05, gk="unknown")).fit(_feats(imgs), cls)
    F = _feats([_jersey(YELLOW), _jersey(YELLOW), _jersey(RED), np.full((96, 48, 3), (40, 140, 50), np.uint8)])
    out = clf.predict_features(F, np.array([CLS_REF, CLS_GK, CLS_PLAYER, CLS_PLAYER]))
    assert out[0] == TEAM_REFEREE            # trọng tài theo class của detector
    assert out[1] == TEAM_UNKNOWN            # thủ môn: không đoán đội (gk=unknown)
    assert out[2] in (0, 1)
    assert out[3] == TEAM_UNKNOWN            # toàn cỏ -> cờ không xác định


def test_vote_by_track_no_switch():
    tid = np.array([1, 1, 1, 1, 2, 2, 3, 3, -1])
    raw = np.array([0, 0, 1, TEAM_UNKNOWN, 1, 1, TEAM_UNKNOWN, TEAM_UNKNOWN, 0])
    v = vote_by_track(tid, raw)
    assert list(v[:4]) == [0, 0, 0, 0]       # đa số = 0, điền cả ô chưa biết
    assert list(v[4:6]) == [1, 1]
    assert list(v[6:8]) == [TEAM_UNKNOWN] * 2  # không có phiếu nào
    assert v[8] == 0                          # chưa có track_id thì giữ nguyên
    sw = switches_per_track(tid, np.arange(len(tid)), v)
    assert (sw.switches == 0).all()
    assert (switches_per_track(tid, np.arange(len(tid)), raw).switches > 0).any()


def test_goalkeeper_team_by_position():
    """Thủ môn đứng nửa trái -> đội có X trung bình thấp hơn; nửa phải -> đội còn lại; hai đội sát nhau -> giữ -1."""
    import pandas as pd

    from soccer_tracking.team.goalkeeper import assign_goalkeepers

    def clip(gk_x, gap):
        rows = []
        for t, (tid, x) in enumerate([(1, 30.0), (2, 30.0 + gap)]):          # đội 0 ở bên trái, đội 1 bên phải
            for f in range(40):
                rows.append({"track_id": tid, "frame": f, "class_id": 2, "team_id": t, "X_m": x})
        for f in range(40):
            rows.append({"track_id": 9, "frame": f, "class_id": 1, "team_id": -1, "X_m": gk_x})
        return pd.DataFrame(rows)

    gk = lambda d: d[d.class_id == 1].team_id.iloc[0]                                    # noqa: E731
    assert gk(assign_goalkeepers(clip(4.0, 15.0))) == 0
    assert gk(assign_goalkeepers(clip(101.0, 15.0))) == 1
    assert gk(assign_goalkeepers(clip(4.0, 0.5))) == -1
    short = clip(4.0, 15.0)
    short = short[~((short.class_id == 1) & (short.frame >= 10))]                         # < 25 frame
    assert gk(assign_goalkeepers(short)) == -1


def test_gsr_ablation_with_precomputed_h(tmp_path):
    """prepare --h-mode kp dùng đúng H có sẵn (không lấy H nhãn), chạy tiếp được; ablate ra đủ nguồn đội."""
    import json

    import pandas as pd

    from soccer_tracking.gsr.prepare import prepare_sequence
    from soccer_tracking.gsr.synthetic import make_fake_dataset
    from soccer_tracking.team.gsr import main

    pytest.importorskip("trackeval")
    data = make_fake_dataset(tmp_path / "SoccerNetGS", "test", n=1, n_frames=30, images=True)
    seq = next((data / "test").glob("SNGS-*"))
    kp, out = tmp_path / "kp", tmp_path / "out"
    prepare_sequence(seq, kp / seq.name, "test", "gt", "gt")
    H = np.load(kp / seq.name / "H_per_frame.npy")
    T = np.array([[1, 0, 0.7], [0, 1, 0], [0, 0, 1]])                # lệch 0.7 m theo X -> phân biệt với H nhãn
    np.save(kp / seq.name / "H_per_frame.npy", T @ H)
    cmd = ["prepare", "--data", str(data), "--h-mode", "kp", "--h-from", str(kp), "--out", str(out), "--skip-existing"]
    main(cmd)
    d = out / "seqs" / "test" / seq.name
    assert np.allclose(np.load(d / "H_per_frame.npy"), T @ H, equal_nan=True)
    assert json.loads((d / "seqinfo.json").read_text(encoding="utf-8"))["h_mode"] == "kp"
    rep = pd.read_csv(out / "results" / "team_prepare_test.csv")
    assert rep.H_median_m[0] == pytest.approx(0.7, abs=0.02)
    stamp = (d / "det_team.npy").stat().st_mtime_ns
    main(cmd)                                                          # chạy lại: bỏ qua video đã xong
    assert (d / "det_team.npy").stat().st_mtime_ns == stamp
    main(["ablate", "--variants", "no_team", "oracle", "--out", str(out)])
    res = pd.read_csv(out / "results" / "team_ablation_test.csv")
    assert list(res.team_source) == ["no_team", "oracle"]
    with pytest.raises(RuntimeError):
        main(["ablate", "--expect", "2", "--out", str(out)])
