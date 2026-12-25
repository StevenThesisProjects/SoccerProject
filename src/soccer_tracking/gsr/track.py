"""Bước 2/3 - chạy tracker trên các sequence đã chuẩn bị, xuất tracks.csv + predictions JSON (định dạng SoccerNet).

    python -m soccer_tracking.gsr.track --split valid --tracker sort B_pitch D_pitch_team_oc D_tuned gnn_tuned

Đầu ra:
    <out>/tracks/<tracker>/<SNGS-xxx>/tracks.csv
    <out>/predictions/SoccerNetGS-<split>/<tracker>/<SNGS-xxx>.json   (nộp được lên server SoccerNet)
    <out>/results/track_<split>.csv                                   (tốc độ + thống kê không cần nhãn)
Tracker thiếu thư viện (bytetrack cần ultralytics, gnn cần torch) sẽ được bỏ qua kèm cảnh báo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..datasets.seq import seq_dirs
from ..io import save_tracks_csv
from ..tracking.registry import load_tracker_config, resolve
from ..tracking.run import load_seq_inputs, run_one
from . import DEFAULT_OUT
from .format import tracks_to_predictions, write_predictions

CLASSES = ["player", "goalkeeper", "referee", "other"]


def class_names(dets_by_frame) -> dict[int, str]:
    out = {}
    for lst in dets_by_frame.values():
        for d in lst:
            out.setdefault(int(d.class_id), d.class_name)
    return out


def track_sequence(seq_dir: Path, names: list[str], cfg: dict, out: Path, split: str,
                   team_source: str = "class", h_gate: bool = False) -> list[dict]:
    inp = load_seq_inputs(seq_dir, "dynamic", h_gate)
    inp["gt"] = None                           # chấm điểm để bước 3
    sn = json.loads((seq_dir / "sn_frames.json").read_text(encoding="utf-8"))
    common = {**cfg.get("common", {}), "classes": CLASSES}
    cn = class_names(inp["dets"])
    rows = []
    for name in names:
        spec = resolve(cfg, name)
        try:
            df, info = run_one(inp, name, spec, common, team_source)
        except ImportError as e:                   # vd thiếu ultralytics / torch
            tqdm.write(f"⚠️  bỏ qua {name}: {e}")
            continue
        td = out / "tracks" / name / seq_dir.name
        td.mkdir(parents=True, exist_ok=True)
        save_tracks_csv(df, td / "tracks.csv")
        preds = tracks_to_predictions(df, inp["H"], sn["image_ids"], sn["video_id"], cn)
        write_predictions(preds, out / "predictions" / f"SoccerNetGS-{split}" / name / f"{seq_dir.name}.json")
        n_pitch = sum(p["bbox_pitch"] is not None for p in preds)
        rows.append({"seq": seq_dir.name, "tracker": name, "fps_tracking": info["fps_tracking"],
                     "n_rows": len(preds), "pitch_ratio": n_pitch / max(len(preds), 1), **info["proxy"]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bước 2/3: chạy tracker trên SoccerNet-GSR")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--tracker", nargs="+", default=["sort", "B_pitch", "D_pitch_team_oc", "D_tuned"])
    ap.add_argument("--config", type=Path, default=None, help="mặc định configs/tracker.yaml")
    ap.add_argument("--team-source", default="class", choices=["class", "mock", "file", "none"])
    ap.add_argument("--h-gate", action="store_true",
                    help="bỏ H ở frame không đạt cổng chất lượng (cần H_gate.npz do `prepare --h-mode gmc` tạo)")
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    a = ap.parse_args(argv)
    cfg = load_tracker_config(a.config)
    dirs = seq_dirs([a.out / "seqs" / a.split])
    rows = []
    for d in tqdm(dirs, desc=f"track {a.split}", unit="seq"):
        rows += track_sequence(d, a.tracker, cfg, a.out, a.split, a.team_source, a.h_gate)
    df = pd.DataFrame(rows)
    (a.out / "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "results" / f"track_{a.split}.csv", index=False)
    if len(df):
        print(df.groupby("tracker", sort=False)[["fps_tracking", "n_ids", "pitch_ratio"]].agg(np.mean).round(2))
    print(f"✅ predictions -> {a.out / 'predictions' / f'SoccerNetGS-{a.split}'}")


if __name__ == "__main__":
    main()
