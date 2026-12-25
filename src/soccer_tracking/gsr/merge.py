"""Bước 2b - nối tracklet dài hạn bằng ReID trên kết quả tracker đã chạy (tracking/merge.py).

    python -m soccer_tracking.gsr.merge --out outputs/soccernet_test/kp_test --split test --tracker gnn_real \
        [--thresh 0.5 0.6 0.7] [--feature reid|hist]

Cần <out>/seqs/<split>/<seq>/reid.npy (reid/extract.py) hoặc appearance.npy (feature=hist).
Mỗi tracker × ngưỡng sinh một tracker mới tên `<tracker>_mr<ngưỡng×100>` (hist: `_mh`), cùng định dạng với gsr.track:
    <out>/tracks/<tên mới>/<seq>/tracks.csv, <out>/predictions/SoccerNetGS-<split>/<tên mới>/<seq>.json
rồi chấm bằng gsr.evaluate như mọi tracker khác. Chọn ngưỡng trên `valid`, chỉ báo cáo ngưỡng đó trên `test`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from ..datasets.seq import load_seq, seq_dirs
from ..io import load_tracks_csv, save_tracks_csv
from ..tracking.merge import merge_tracks
from . import DEFAULT_OUT
from .format import tracks_to_predictions, write_predictions
from .track import class_names


def merged_name(tracker: str, feature: str, thresh: float) -> str:
    return f"{tracker}_m{'r' if feature == 'reid' else 'h'}{round(thresh * 100):d}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bước 2b: nối tracklet dài hạn bằng ReID")
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--tracker", nargs="+", required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/merge.yaml"))
    ap.add_argument("--thresh", type=float, nargs="+", default=None, help="ghi đè ngưỡng (nhiều giá trị = quét)")
    ap.add_argument("--feature", choices=["reid", "hist"], default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8")) if a.config.exists() else {}
    if a.feature:
        cfg["feature"] = a.feature
    threshs = a.thresh or [cfg.get("thresh", 0.6)]
    rows = []
    for d in tqdm(seq_dirs([a.out / "seqs" / a.split]), desc=f"merge {a.split}", unit="seq"):
        s = load_seq(d)
        feat = s.reid_by_frame if cfg.get("feature", "reid") == "reid" else s.app_by_frame
        if feat is None:
            tqdm.write(f"⚠️  {d.name}: thiếu {'reid.npy' if cfg.get('feature', 'reid') == 'reid' else 'appearance.npy'}"
                       " -> bỏ qua")
            continue
        sn = json.loads((d / "sn_frames.json").read_text(encoding="utf-8"))
        cn = class_names(s.dets_by_frame)
        for t in a.tracker:
            p = a.out / "tracks" / t / d.name / "tracks.csv"
            if not p.exists():
                continue
            tr = load_tracks_csv(p)
            for th in threshs:
                name = merged_name(t, cfg.get("feature", "reid"), th)
                df, st = merge_tracks(tr, s.dets_by_frame, feat, cn, **{**cfg, "thresh": th, "fps": s.fps})
                td = a.out / "tracks" / name / d.name
                td.mkdir(parents=True, exist_ok=True)
                save_tracks_csv(df, td / "tracks.csv")
                preds = tracks_to_predictions(df, s.H, sn["image_ids"], sn["video_id"], cn)
                write_predictions(preds, a.out / "predictions" / f"SoccerNetGS-{a.split}" / name / f"{d.name}.json")
                rows.append({"seq": d.name, "tracker": name, "base": t, "thresh": th, **st})
    df = pd.DataFrame(rows)
    (a.out / "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "results" / f"merge_{a.split}.csv", index=False)
    if len(df):
        print(df.groupby("tracker")[["n_ids_before", "n_ids_after", "n_merged"]].mean().round(1))
    print(f"✅ chấm: python -m soccer_tracking.gsr.evaluate --data data/SoccerNetGS --split {a.split} --out {a.out}")


if __name__ == "__main__":
    main()
