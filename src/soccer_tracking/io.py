"""Đọc/ghi file trung gian theo schema chung (docs/schema.md).

    from soccer_tracking.io import load_detections
    dets_by_frame, meta = load_detections("outputs/clip01/step1/detections_v2.parquet")
    df, meta = load_detections(path, as_dataframe=True)
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .types import (
    DETECTION_COLUMNS,
    SCHEMA_VERSION,
    TRACK_COLUMNS,
    Detection,
    Track,
)

PathLike = str | Path


# ───────────────────────── Detections ─────────────────────────
def meta_path_for(path: PathLike) -> Path:
    """detections_v2.parquet -> detections_v2.meta.json"""
    p = Path(path)
    return p.with_name(p.stem + ".meta.json")


def detections_to_df(dets_by_frame: Mapping[int, Iterable[Detection]]) -> pd.DataFrame:
    rows = [
        {
            "frame_id": d.frame_id, "det_id": d.det_id,
            "x1": d.bbox[0], "y1": d.bbox[1], "x2": d.bbox[2], "y2": d.bbox[3],
            "conf": d.conf, "class_id": d.class_id, "class_name": d.class_name,
        }
        for fid in sorted(dets_by_frame)
        for d in dets_by_frame[fid]
    ]
    df = pd.DataFrame(rows, columns=list(DETECTION_COLUMNS))
    return df.astype(DETECTION_COLUMNS)


def df_to_detections(df: pd.DataFrame, n_frames: int | None = None) -> dict[int, list[Detection]]:
    """DataFrame -> {frame_id: [Detection, ...]}. Frame không có detection vẫn có key (list rỗng)."""
    validate_columns(df, DETECTION_COLUMNS, "detections")
    if n_frames is None:
        n_frames = int(df["frame_id"].max()) + 1 if len(df) else 0
    out: dict[int, list[Detection]] = {i: [] for i in range(n_frames)}
    cols = ["frame_id", "x1", "y1", "x2", "y2", "conf", "class_id", "class_name", "det_id"]
    for fid, x1, y1, x2, y2, conf, cid, cname, did in df[cols].itertuples(index=False, name=None):
        out.setdefault(int(fid), []).append(
            Detection(int(fid), (float(x1), float(y1), float(x2), float(y2)),
                      float(conf), int(cid), str(cname), int(did))
        )
    return out


def save_detections(
    dets_by_frame: Mapping[int, Iterable[Detection]],
    path: PathLike,
    meta: dict | None = None,
) -> Path:
    """Ghi .parquet (khuyến nghị) hoặc .pkl + file meta JSON cạnh bên."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = detections_to_df(dets_by_frame)

    if path.suffix == ".parquet":
        df.to_parquet(path, index=False, compression="zstd")
    elif path.suffix in (".pkl", ".pickle"):
        df.to_pickle(path)
    else:
        raise ValueError(f"Định dạng không hỗ trợ: {path.suffix} (dùng .parquet hoặc .pkl)")

    meta = dict(meta or {})
    meta.setdefault("schema_version", SCHEMA_VERSION)
    meta.setdefault("n_frames", len(dets_by_frame))
    meta["n_detections"] = int(len(df))
    meta["columns"] = DETECTION_COLUMNS
    meta_path_for(path).write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_detections(path: PathLike, as_dataframe: bool = False):
    """Trả về (dets_by_frame | DataFrame, meta). meta = {} nếu thiếu file .meta.json."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    else:
        raise ValueError(f"Định dạng không hỗ trợ: {path.suffix}")

    mp = meta_path_for(path)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    ver = meta.get("schema_version")
    if ver and ver.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(f"Schema {ver} không tương thích với code (schema {SCHEMA_VERSION}).")

    df = df.astype(DETECTION_COLUMNS)
    if as_dataframe:
        return df, meta
    return df_to_detections(df, n_frames=meta.get("n_frames")), meta


# ───────────────────────── Tracks ─────────────────────────
def tracks_to_df(tracks: Iterable[Track]) -> pd.DataFrame:
    df = pd.DataFrame([t.to_row() for t in tracks], columns=list(TRACK_COLUMNS))
    df = df.astype(TRACK_COLUMNS)
    return df.sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)


def save_tracks_csv(tracks: Iterable[Track] | pd.DataFrame, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = tracks if isinstance(tracks, pd.DataFrame) else tracks_to_df(tracks)
    validate_columns(df, TRACK_COLUMNS, "tracks")
    df[list(TRACK_COLUMNS)].to_csv(path, index=False, float_format="%.3f")
    return path


def load_tracks_csv(path: PathLike) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_columns(df, TRACK_COLUMNS, "tracks")
    return df.astype(TRACK_COLUMNS)


def tracks_to_mot(tracks_csv: PathLike, out_txt: PathLike, include_predicted: bool = False) -> Path:
    """tracks.csv -> MOTChallenge txt cho TrackEval.

    Dòng MOT: frame(1-based), id, bb_left, bb_top, bb_width, bb_height, conf, -1, -1, -1
    """
    df = load_tracks_csv(tracks_csv)
    if not include_predicted:
        df = df[df["is_predicted"] == 0]
    mot = pd.DataFrame({
        "frame": df["frame_id"] + 1,
        "id": df["track_id"],
        "x": df["x1"], "y": df["y1"],
        "w": df["x2"] - df["x1"], "h": df["y2"] - df["y1"],
        "conf": df["conf"], "a": -1, "b": -1, "c": -1,
    })
    out_txt = Path(out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    mot.to_csv(out_txt, header=False, index=False, float_format="%.2f")
    return out_txt


# ───────────────────────── Utils ─────────────────────────
def validate_columns(df: pd.DataFrame, spec: Mapping[str, str], name: str) -> None:
    missing = [c for c in spec if c not in df.columns]
    if missing:
        raise ValueError(f"File {name} thiếu cột {missing}. Xem docs/schema.md")


def bboxes_array(dets: Iterable[Detection]) -> np.ndarray:
    """[Detection] -> np.ndarray (N, 5) [x1, y1, x2, y2, conf] - format tracker hay dùng."""
    arr = [(*d.bbox, d.conf) for d in dets]
    return np.asarray(arr, dtype=np.float32).reshape(-1, 5)


def save_tracks_json(df: pd.DataFrame, path: PathLike, meta: dict | None = None, fps: float = 25.0) -> Path:
    """tracks.csv -> tracks.json gom theo track (tiện cho trajectory/heatmap, Task 5.1).

    {"meta": {...}, "tracks": [{"track_id", "team_id", "class_id", "frames": [...], "t_sec": [...],
                                "X": [...], "Y": [...], "u": [...], "v": [...], "conf": [...]}, ...]}
    NaN -> null.
    """
    def clean(a):
        return [None if not np.isfinite(x) else round(float(x), 3) for x in a]

    tracks = []
    for tid, g in df.sort_values(["track_id", "frame_id"]).groupby("track_id"):
        tracks.append({
            "track_id": int(tid), "team_id": int(g["team_id"].mode().iat[0]),
            "class_id": int(g["class_id"].mode().iat[0]),
            "frames": g["frame_id"].astype(int).tolist(), "t_sec": clean(g["frame_id"].to_numpy() / fps),
            "X": clean(g["X_m"].to_numpy()), "Y": clean(g["Y_m"].to_numpy()),
            "u": clean(g["u"].to_numpy()), "v": clean(g["v"].to_numpy()), "conf": clean(g["conf"].to_numpy()),
        })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": {"schema_version": SCHEMA_VERSION, "fps": fps, **(meta or {})},
                                "tracks": tracks}, ensure_ascii=False, default=str), encoding="utf-8")
    return path
