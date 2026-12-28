"""Kiểm evaluate_tracks với đáp án tính tay (cần TrackEval; CI có cài)."""

import numpy as np
import pandas as pd
import pytest

from soccer_tracking.eval.mot import evaluate_tracks

N = 10          # số frame
COLS = ["frame_id", "id", "x1", "y1", "x2", "y2"]


@pytest.fixture(autouse=True)
def _need_trackeval():
    pytest.importorskip("trackeval")


def make_gt() -> pd.DataFrame:
    """2 cầu thủ đứng xa nhau (IoU = 0), mỗi người có box ở cả 10 frame -> 20 box nhãn."""
    rows = [(f, i, x, 100, x + 40, 200) for f in range(N) for i, x in ((1, 100), (2, 800))]
    return pd.DataFrame(rows, columns=COLS)


def make_tracks(gt: pd.DataFrame) -> pd.DataFrame:
    return gt.rename(columns={"id": "track_id"}).assign(conf=1.0)


def test_perfect_tracks():
    gt = make_gt()
    m = evaluate_tracks(gt, make_tracks(gt), n_frames=N)
    for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1"):
        assert m[k] == pytest.approx(100), k
    assert (m["IDSW"], m["Frag"], m["CLR_FP"], m["CLR_FN"]) == (0, 0, 0, 0)
    assert (m["GT_Dets"], m["GT_IDs"], m["IDs"]) == (20, 2, 2)


def test_one_id_switch():
    """Cầu thủ 2 bị đổi ID (2 -> 3) từ frame 5; mọi box vẫn đúng vị trí.

    MOTA = 1 - (0 FN + 0 FP + 1 IDSW) / 20 = 0.95
    IDF1: ghép 1-1 tốt nhất được 10 + 5 = 15 box -> 2·15 / (20 + 20) = 0.75
    AssA: 10 box của cầu thủ 1 có A = 1; 10 box của cầu thủ 2 có A = 5 / 10 -> trung bình 0.75
    HOTA = sqrt(DetA · AssA) = sqrt(1 · 0.75)
    """
    gt = make_gt()
    tr = make_tracks(gt)
    tr.loc[(tr.track_id == 2) & (tr.frame_id >= 5), "track_id"] = 3
    m = evaluate_tracks(gt, tr, n_frames=N)
    assert m["IDSW"] == 1 and m["Frag"] == 0
    assert m["MOTA"] == pytest.approx(95)
    assert m["IDF1"] == pytest.approx(75)
    assert m["DetA"] == pytest.approx(100)
    assert m["AssA"] == pytest.approx(75)
    assert m["HOTA"] == pytest.approx(100 * np.sqrt(0.75))


def test_missed_and_false_boxes():
    """Cầu thủ 2 bị sót ở frame 4, 5 (2 FN, track bị đứt 1 lần) và có 1 box thừa ở chỗ trống (1 FP).

    TP = 18. MOTA = 1 - (2 + 1 + 0) / 20 = 0.85; IDF1 = 2·18 / (20 + 19); DetA = 18 / (18 + 2 + 1)
    """
    gt = make_gt()
    tr = make_tracks(gt)
    tr = tr[~((tr.track_id == 2) & tr.frame_id.isin([4, 5]))]
    extra = pd.DataFrame([(0, 9, 1500, 600, 1540, 700, 1.0)], columns=list(tr.columns))
    m = evaluate_tracks(gt, pd.concat([tr, extra], ignore_index=True), n_frames=N)
    assert (m["CLR_FN"], m["CLR_FP"], m["IDSW"], m["Frag"]) == (2, 1, 0, 1)
    assert m["MOTA"] == pytest.approx(85)
    assert m["IDF1"] == pytest.approx(100 * 36 / 39)
    assert m["DetA"] == pytest.approx(100 * 18 / 21)
