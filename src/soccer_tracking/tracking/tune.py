"""Tối ưu tham số tracker bằng random search (Task 3.8).

    # cổ điển (D) trên các sequence val có GT
    python -m soccer_tracking.tracking.tune --seqs outputs/sim/val --base D_pitch_team_oc --trials 40
    # GNN: cửa sổ K, ngưỡng edge, số neighbor, max_age
    python -m soccer_tracking.tracking.tune --seqs outputs/sim/val --base gnn --space gnn --trials 25
    # kiểm tra lại cấu hình tốt nhất trên test (không tune trên test!)
    python -m soccer_tracking.tracking.tune --seqs outputs/sim/test --eval-only outputs/tune/D_pitch_team_oc/best.yaml

Đầu ra outputs/tune/<base>/: trials.csv, best.yaml (dán vào configs/tracker.yaml), best.json.
Mục tiêu mặc định: HOTA trung bình các sequence (đổi bằng --objective IDF1).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .registry import load_tracker_config, resolve
from .run import load_seq_inputs, run_one

SPACES = {
    "classic": {
        "w_dist": ("uniform", 0.5, 2.0), "w_iou": ("uniform", 0.0, 2.0), "w_team": ("choice", [0.0, 0.2, 0.5, 1.0]),
        "w_ocm": ("uniform", 0.0, 0.5), "max_age": ("int", 15, 75), "match_thresh": ("uniform", 0.55, 0.95),
        "match_thresh_low": ("uniform", 0.35, 0.85), "high_thresh": ("uniform", 0.35, 0.7),
        "new_track_thresh": ("uniform", 0.45, 0.85), "d_norm": ("uniform", 1.5, 5.0),
        "sigma_a": ("uniform", 1.0, 8.0), "sigma_px": ("uniform", 1.0, 6.0), "ocr_thresh": ("uniform", 0.5, 1.0),
        "gate_margin": ("uniform", 0.8, 3.0),
    },
    "gnn": {
        "window": ("choice", [4, 6, 8, 10]), "edge_thresh": ("uniform", 0.2, 0.8),
        "edge_thresh_low": ("uniform", 0.4, 0.95), "k_neighbors": ("choice", [2, 3, 5]),
        "max_age": ("int", 15, 75), "high_thresh": ("uniform", 0.35, 0.7), "new_track_thresh": ("uniform", 0.45, 0.85),
    },
}


def sample(space: dict, rng) -> dict:
    out = {}
    for k, (kind, *a) in space.items():
        if kind == "uniform":
            out[k] = round(float(rng.uniform(a[0], a[1])), 3)
        elif kind == "int":
            out[k] = int(rng.integers(a[0], a[1] + 1))
        else:
            out[k] = a[0][int(rng.integers(len(a[0])))]
    return out


def evaluate_spec(inputs: list[dict], name: str, spec: dict, common: dict, team_source: str, team_noise: float):
    ms = []
    for inp in inputs:
        _, info = run_one(inp, name, spec, common, team_source, team_noise)
        ms.append(info["metrics"])
    keys = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag")
    return {k: float(np.mean([m[k] for m in ms])) for k in keys}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 3.8 - random search tham số tracker")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--base", default="D_pitch_team_oc")
    ap.add_argument("--space", choices=list(SPACES), default="classic")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--objective", default="HOTA")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--team-source", default="class")
    ap.add_argument("--team-noise", type=float, default=0.0, help="giả lập team classifier sai x%% (cần det_team)")
    ap.add_argument("--h-mode", default="dynamic")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--eval-only", type=Path, default=None, help="chỉ chấm 1 file best.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from ..datasets.seq import seq_dirs
    cfg = load_tracker_config(a.config)
    common = cfg.get("common", {})
    inputs = [load_seq_inputs(d, a.h_mode) for d in seq_dirs(a.seqs)]
    print(f"{len(inputs)} sequence")

    if a.eval_only:
        spec = yaml.safe_load(a.eval_only.read_text(encoding="utf-8"))
        m = evaluate_spec(inputs, "eval", spec, common, a.team_source, a.team_noise)
        print(json.dumps(m, indent=2))
        return

    base = resolve(cfg, a.base)
    out = a.out or Path("outputs/tune") / a.base
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    t0 = time.time()
    base_m = evaluate_spec(inputs, a.base, base, common, a.team_source, a.team_noise)
    rows.append({"trial": 0, **{f"p_{k}": base.get(k) for k in SPACES[a.space]}, **base_m})
    best, best_spec = base_m[a.objective], base
    print(f"base: {a.objective}={best:.2f} " + " ".join(f"{k}={v:.1f}" for k, v in base_m.items()))
    for i in range(1, a.trials + 1):
        p = sample(SPACES[a.space], rng)
        spec = {**base, **p}
        m = evaluate_spec(inputs, a.base, spec, common, a.team_source, a.team_noise)
        rows.append({"trial": i, **{f"p_{k}": v for k, v in p.items()}, **m})
        tag = ""
        if m[a.objective] > best:
            best, best_spec, tag = m[a.objective], spec, "  ← best"
        print(f"[{i:03d}] {a.objective}={m[a.objective]:.2f} IDF1={m['IDF1']:.1f} IDSW={m['IDSW']:.1f}"
              f" ({time.time() - t0:.0f}s){tag}")
        pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
    (out / "best.yaml").write_text(yaml.safe_dump(best_spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out / "best.json").write_text(json.dumps({"objective": a.objective, "value": best, "base": base_m,
                                               "best_spec": best_spec,
                                               "best_metrics": rows[int(np.argmax([r[a.objective] for r in rows]))],
                                               "seqs": [str(s) for s in a.seqs], "team_source": a.team_source,
                                               "team_noise": a.team_noise}, indent=2, default=str), encoding="utf-8")
    print(f"✅ best {a.objective}={best:.2f} -> {out / 'best.yaml'}")


if __name__ == "__main__":
    main()
