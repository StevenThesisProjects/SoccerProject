import numpy as np
import pytest

from soccer_tracking.io import (
    load_detections,
    load_tracks_csv,
    meta_path_for,
    save_detections,
    save_tracks_csv,
    tracks_to_mot,
)
from soccer_tracking.tracking import BaseTracker, run_tracker
from soccer_tracking.types import Detection, Track


def _fake_dets():
    return {
        0: [Detection(0, (10.5, 20.0, 30.0, 80.0), 0.91, 0, "player", 0),
            Detection(0, (100, 50, 120, 110), 0.12, 1, "goalkeeper", 1)],
        1: [],  # frame rỗng phải giữ lại
        2: [Detection(2, (11, 21, 31, 81), 0.88, 0, "player", 0)],
    }


@pytest.mark.parametrize("ext", ["parquet", "pkl"])
def test_detections_roundtrip(tmp_path, ext):
    dets = _fake_dets()
    p = save_detections(dets, tmp_path / f"detections_v2.{ext}", {"video": "x.mp4"})
    assert meta_path_for(p).exists()

    loaded, meta = load_detections(p)
    assert meta["schema_version"] == "2.0" and meta["n_detections"] == 3
    assert sorted(loaded) == [0, 1, 2] and loaded[1] == []
    d = loaded[0][0]
    assert d.bbox == pytest.approx((10.5, 20.0, 30.0, 80.0))
    assert d.class_name == "player" and d.det_id == 0
    assert d.foot_point == pytest.approx((20.25, 80.0))
    assert not hasattr(d, "crop") or callable(d.crop)  # crop là method, không phải data

    df, _ = load_detections(p, as_dataframe=True)
    assert list(df.columns)[:3] == ["frame_id", "det_id", "x1"]


def test_crop_from_frame():
    frame = np.zeros((100, 200, 3), np.uint8)
    d = Detection(0, (10, 20, 30, 80), 0.9, 0)
    assert d.crop(frame, pad=0).shape == (60, 20, 3)
    assert d.torso_crop(frame).shape[0] == 21


class EchoTracker(BaseTracker):
    """Tracker giả: mỗi detection = 1 track id theo det_id."""

    def update(self, frame_id, detections, H=None, teams=None, appearance=None):
        return [Track(frame_id, d.det_id + 1, d.bbox, d.conf, d.class_id,
                      team_id=(teams[i] if teams else -1),
                      pitch_xy=(1.0, 2.0) if H is not None else None)
                for i, d in enumerate(detections)]


def test_tracks_csv_and_mot(tmp_path):
    tracks = run_tracker(EchoTracker(), _fake_dets(), H_per_frame={0: np.eye(3)})
    csv = save_tracks_csv(tracks, tmp_path / "tracks.csv")
    df = load_tracks_csv(csv)
    assert len(df) == 3 and df["X_m"].isna().sum() == 1
    mot = tracks_to_mot(csv, tmp_path / "tracks_mot.txt")
    first = mot.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert first[0] == "1" and first[1] == "1"  # frame 1-based
    assert float(first[4]) == pytest.approx(19.5)  # width
