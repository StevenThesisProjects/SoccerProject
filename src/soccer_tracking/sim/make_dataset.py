"""Sinh bộ sequence mô phỏng train/val/test (chia theo sequence, không trộn frame).

    python -m soccer_tracking.sim.make_dataset --out outputs/sim --train 16 --val 4 --test 4 --frames 500
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..datasets.seq import sim_to_seq
from .scene import SimConfig, simulate


def random_config(seed: int, n_frames: int) -> SimConfig:
    rng = np.random.default_rng(10_000 + seed)
    return SimConfig(n_frames=n_frames, seed=seed, compact=float(rng.uniform(0.55, 1.0)),
                     fp_per_frame=float(rng.uniform(0.2, 1.2)), fn_rate=float(rng.uniform(0.02, 0.07)),
                     box_noise=float(rng.uniform(0.02, 0.05)), n_chasers=(1, int(rng.integers(2, 5))),
                     f_range=(float(rng.uniform(1500, 1900)), float(rng.uniform(2100, 2600))),
                     app_noise=float(rng.uniform(0.2, 0.45)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/sim"))
    ap.add_argument("--train", type=int, default=16)
    ap.add_argument("--val", type=int, default=4)
    ap.add_argument("--test", type=int, default=4)
    ap.add_argument("--frames", type=int, default=500)
    a = ap.parse_args(argv)
    seed = 0
    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        for _ in range(n):
            cfg = random_config(seed, a.frames)
            d = sim_to_seq(simulate(cfg), a.out / split / f"sim_{seed:04d}", f"sim_{seed:04d}", split)
            print(f"{split}: {d}  compact={cfg.compact:.2f} fp={cfg.fp_per_frame:.2f}")
            seed += 1


if __name__ == "__main__":
    main()
