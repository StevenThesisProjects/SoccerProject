"""Đánh giá tracking bằng TrackEval (HOTA, DetA, AssA, MOTA, IDF1, IDSW, Frag) - Task 3.8 / bản khởi đầu cho M4.

    from soccer_tracking.eval.mot import evaluate_tracks
    m = evaluate_tracks(gt_df, tracks_df, n_frames=218, width=1920, height=1080)
    m["HOTA"], m["IDF1"], m["IDSW"]

gt_df    : frame_id(0-based), id, x1, y1, x2, y2 [, cls, vis]    (datasets.seq.read_mot_gt)
tracks_df: schema tracks.csv (frame_id, track_id, x1..y2, conf, ...)

Cài: pip install git+https://github.com/SoccerNet/sn-trackeval.git
(fork của TrackEval, thêm GS-HOTA - cho kết quả MOT y hệt)
M4 có thể thay bằng script riêng (Task 7.3); giữ nguyên chữ ký hàm để tune.py dùng lại.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

for _alias, _t in (("float", float), ("int", int), ("bool", bool)):   # TrackEval dùng alias numpy cũ
    if not hasattr(np, _alias):
        setattr(np, _alias, _t)

METRIC_KEYS = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDP", "IDR", "IDSW", "Frag", "MT", "ML",
               "CLR_FP", "CLR_FN", "Dets", "GT_Dets", "IDs", "GT_IDs"]


def _write_mot(df: pd.DataFrame, path: Path, id_col: str, gt: bool):
    if len(df) == 0:
        path.write_text("", encoding="utf-8")
        return
    w, h = df.x2 - df.x1, df.y2 - df.y1
    cols = [df.frame_id + 1, df[id_col], df.x1, df.y1, w, h]
    if gt:
        cols += [np.ones(len(df)), np.ones(len(df)), df.get("vis", pd.Series(np.ones(len(df)), index=df.index))]
    else:
        cols += [df.get("conf", pd.Series(np.ones(len(df)), index=df.index)), -np.ones(len(df)),
                 -np.ones(len(df)), -np.ones(len(df))]
    np.savetxt(path, np.column_stack([np.asarray(c, float) for c in cols]), delimiter=",", fmt="%.3f")


def evaluate_tracks(gt_df: pd.DataFrame, tracks_df: pd.DataFrame, n_frames: int, width: int = 1920,
                    height: int = 1080, seq: str = "seq", min_vis: float = 0.0) -> dict:
    import trackeval

    gt_df = gt_df[gt_df.get("vis", 1.0) >= min_vis] if "vis" in gt_df else gt_df
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gdir = tmp / "gt" / "SOCCER-val" / seq
        (gdir / "gt").mkdir(parents=True)
        _write_mot(gt_df, gdir / "gt" / "gt.txt", "id", gt=True)
        (gdir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=25\nseqLength={n_frames}\n"
            f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n", encoding="utf-8")
        (tmp / "seqmap.txt").write_text(f"name\n{seq}\n", encoding="utf-8")
        tdir = tmp / "trk" / "SOCCER-val" / "trk" / "data"
        tdir.mkdir(parents=True)
        _write_mot(tracks_df, tdir / f"{seq}.txt", "track_id", gt=False)

        ecfg = trackeval.Evaluator.get_default_eval_config()
        ecfg.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_ONLY_COMBINED=False, PRINT_CONFIG=False,
                    TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
                    OUTPUT_EMPTY_CLASSES=False, DISPLAY_LESS_PROGRESS=True)
        dcfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dcfg.update(GT_FOLDER=str(tmp / "gt"), TRACKERS_FOLDER=str(tmp / "trk"), BENCHMARK="SOCCER",
                    SPLIT_TO_EVAL="val", TRACKERS_TO_EVAL=["trk"], CLASSES_TO_EVAL=["pedestrian"],
                    DO_PREPROC=False, SEQMAP_FILE=str(tmp / "seqmap.txt"), PRINT_CONFIG=False,
                    SKIP_SPLIT_FOL=False)
        with contextlib.redirect_stdout(io.StringIO()):
            ev = trackeval.Evaluator(ecfg)
            res, _ = ev.evaluate([trackeval.datasets.MotChallenge2DBox(dcfg)],
                                 [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                                  trackeval.metrics.Identity({"PRINT_CONFIG": False})])   # Count tự thêm
        r = res["MotChallenge2DBox"]["trk"][seq]["pedestrian"]
    out = {}
    for grp in r.values():
        for k, v in grp.items():
            if k in METRIC_KEYS:
                out[k] = float(np.mean(v)) if np.ndim(v) else float(v)
    for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDP", "IDR"):
        if k in out:
            out[k] *= 100.0
    return out


def tracks_to_df(tracks) -> pd.DataFrame:
    from ..io import tracks_to_df as _t
    return _t(tracks)
