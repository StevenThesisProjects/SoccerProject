"""Chạy nhiều tracker trên nhiều sequence có GT -> bảng so sánh (dùng cho ablation A–D + GNN, Task 7.4).

    python -m soccer_tracking.tracking.benchmark --seqs outputs/sim/test \
        --tracker bytetrack sort B_pitch C_pitch_team D_pitch_team_oc gnn --out outputs/bench/sim_test
    # tracker lấy từ file yaml (vd best.yaml của tune):  --extra D_tuned=outputs/tune/D_pitch_team_oc/best.yaml

Đầu ra: <out>/per_seq.csv, <out>/summary.csv, <out>/summary.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from ..datasets.seq import seq_dirs
from .registry import load_tracker_config, resolve
from .run import load_seq_inputs, run_one

KEYS = ["HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--tracker", nargs="*", default=[])
    ap.add_argument("--extra", nargs="*", default=[], help="tên=đường_dẫn_yaml")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--team-source", default="class")
    ap.add_argument("--team-noise", type=float, default=0.0)
    ap.add_argument("--h-mode", default="dynamic")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = load_tracker_config(a.config)
    specs = {n: resolve(cfg, n) for n in a.tracker}
    for e in a.extra:
        n, p = e.split("=", 1)
        specs[n] = yaml.safe_load(Path(p).read_text(encoding="utf-8"))
    rows = []
    for d in seq_dirs(a.seqs):
        inp = load_seq_inputs(d, a.h_mode)
        for n, spec in specs.items():
            _, info = run_one(inp, n, spec, cfg.get("common", {}), a.team_source, a.team_noise)
            rows.append({"seq": d.name, "tracker": n, **{k: info["metrics"][k] for k in KEYS},
                         "fps": info["fps_tracking"]})
            print(f"{d.name:12s} {n:22s} " + " ".join(f"{k}={info['metrics'][k]:.1f}" for k in KEYS))
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "per_seq.csv", index=False)
    summ = df.groupby("tracker", sort=False)[KEYS + ["fps"]].mean().round(2)
    summ.to_csv(a.out / "summary.csv")
    md = ["| Tracker | " + " | ".join(KEYS) + " | FPS |", "|---" * (len(KEYS) + 2) + "|"]
    for n, r in summ.iterrows():
        md.append(f"| {n} | " + " | ".join(f"{r[k]:.1f}" for k in KEYS) + f" | {r['fps']:.0f} |")
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
