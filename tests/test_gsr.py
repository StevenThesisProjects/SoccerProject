"""Pipeline 3 bước SoccerNet-GSR trên dataset giả (mô phỏng) - không cần tải dữ liệu thật."""

import json

import numpy as np
import pytest

from soccer_tracking.gsr.format import load_labels, objects_df, ours_to_sn, sn_to_ours
from soccer_tracking.gsr.prepare import prepare_sequence
from soccer_tracking.gsr.synthetic import make_fake_dataset
from soccer_tracking.gsr.track import track_sequence
from soccer_tracking.tracking.registry import load_tracker_config


@pytest.fixture(scope="module")
def gsr(tmp_path_factory):
    root = tmp_path_factory.mktemp("gsr")
    data = make_fake_dataset(root / "SoccerNetGS", "valid", n=1, n_frames=60)
    seq = data / "valid" / "SNGS-900"
    out = root / "out"
    rep = prepare_sequence(seq, out / "seqs" / "valid" / seq.name, "valid", "gt", "gt")
    cfg = load_tracker_config("configs/tracker.yaml")
    rows = track_sequence(out / "seqs" / "valid" / seq.name, ["sort", "B_pitch"], cfg, out, "valid")
    return data, out, rep, rows


def test_coordinate_roundtrip():
    xy = np.array([[0.0, 0.0], [-52.5, -34.0]])
    assert np.allclose(ours_to_sn(sn_to_ours(xy)), xy)
    assert np.allclose(sn_to_ours([[-52.5, -34.0]]), [[0, 0]])


def test_prepare_fits_exact_h(gsr):
    _, out, rep, _ = gsr
    assert rep["H_coverage"] == 1.0
    assert rep["H_median_m"] < 0.01                     # mô phỏng: điểm GT nằm đúng trên mặt phẳng H
    d = out / "seqs" / "valid" / "SNGS-900"
    for f in ("detections_v2.parquet", "H_per_frame.npy", "gt.txt", "sn_frames.json", "H_quality.csv"):
        assert (d / f).exists()
    assert rep["gt_speed_p95"] < 12                    # cầu thủ mô phỏng chạy ≤ 9 m/s


def test_predictions_format(gsr):
    data, out, _, rows = gsr
    assert {r["tracker"] for r in rows} == {"sort", "B_pitch"}
    pred_path = out / "predictions" / "SoccerNetGS-valid" / "B_pitch" / "SNGS-900.json"
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    p = pred["predictions"][0]
    assert p["supercategory"] == "object" and set(p["attributes"]) == {"role", "jersey", "team"}
    assert set(p["bbox_image"]) == {"x", "y", "w", "h"} and len(p["bbox_pitch"]) == 6
    gt_ids = {im["image_id"] for im in load_labels(data / "valid" / "SNGS-900" / "Labels-GameState.json")["images"]}
    assert {q["image_id"] for q in pred["predictions"]} <= gt_ids
    # điểm chân dự đoán gần GT (cùng frame, cùng hệ toạ độ SoccerNet)
    gt = objects_df(load_labels(data / "valid" / "SNGS-900" / "Labels-GameState.json"))
    g0 = gt[gt.image_id == p["image_id"]][["x_bottom_middle", "y_bottom_middle"]].to_numpy()
    q = np.array([p["bbox_pitch"]["x_bottom_middle"], p["bbox_pitch"]["y_bottom_middle"]])
    assert np.min(np.linalg.norm(g0 - q, axis=1)) < 1.0


def test_evaluate_gs_hota(gsr):
    trackeval = pytest.importorskip("trackeval")
    if not hasattr(trackeval.datasets, "SoccerNetGS"):
        pytest.skip("cần sn-trackeval")
    from soccer_tracking.gsr.evaluate import evaluate_variant
    data, out, _, _ = gsr
    rows = evaluate_variant(data, out / "predictions", "valid", ["B_pitch"], ["SNGS-900"], "pitch_loc")
    comb = next(r for r in rows if r["seq"] == "COMBINED")
    assert comb["HOTA"] > 80


def test_yolo_data_export(tmp_path):
    from soccer_tracking.gsr.synthetic import make_fake_dataset
    from soccer_tracking.gsr.yolo_data import main

    data = make_fake_dataset(tmp_path / "SoccerNetGS", "train", n=1, n_frames=10, images=True, seed0=900)
    make_fake_dataset(data, "valid", n=1, n_frames=10, images=True, seed0=950)
    out = tmp_path / "yolo"
    main(["--data", str(data), "--out", str(out), "--stride", "2", "5"])
    imgs, labels = sorted((out / "images" / "train").iterdir()), sorted((out / "labels" / "train").iterdir())
    assert len(imgs) == len(labels) == 5 and len(list((out / "images" / "valid").iterdir())) == 2
    rows = [ln.split() for ln in labels[0].read_text().splitlines()]
    assert rows and all(r[0] in {"1", "2", "3"} and all(0 <= float(v) <= 1 for v in r[1:]) for r in rows)
    assert "2: player" in (out / "data.yaml").read_text()
    out2 = tmp_path / "yolo_small"
    main(["--data", str(data), "--out", str(out2), "--stride", "5", "5", "--max-side", "320"])
    import cv2
    im = cv2.imread(str(next((out2 / "images" / "train").iterdir())))
    assert max(im.shape[:2]) == 320
