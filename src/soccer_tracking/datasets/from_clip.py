"""Gom output của 1 clip nhóm thành sequence chuẩn (cho tune tracker / fine-tune GNN).

    python -m soccer_tracking.datasets.from_clip --video data/videos/clip01.mp4 --split train
        đọc: outputs/clip01/step1/detections_v2.parquet, outputs/clip01/homography/H_per_frame.npy,
             outputs/clip01/appearance/appearance.npy (nếu có), outputs/clip01/team/det_team.npy (nếu có),
             data/gt/clip01/gt.txt (GT của M4, MOT 1.1)
        ghi: data/seqs/team/<split>/clip01/

Chia train/val/test THEO CLIP (Task 3.11), không chia theo frame trong cùng clip.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..appearance import unflatten
from ..io import load_detections
from .seq import read_mot_gt, write_seq


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", type=Path, default=Path("data/seqs/team"))
    ap.add_argument("--gt", type=Path, default=None)
    a = ap.parse_args(argv)
    clip = a.video.stem
    base = Path("outputs") / clip
    dets, meta = load_detections(base / "step1" / "detections_v2.parquet")
    vi = meta.get("video_info", {})
    n = int(meta.get("n_frames", len(dets)))
    H = np.load(base / "homography" / "H_per_frame.npy") if (base / "homography" / "H_per_frame.npy").exists() else None
    app = unflatten(np.load(base / "appearance" / "appearance.npy"), dets) \
        if (base / "appearance" / "appearance.npy").exists() else None
    team = None
    if (base / "team" / "det_team.npy").exists():
        T, team, r = np.load(base / "team" / "det_team.npy"), {}, 0
        for f in sorted(dets):
            team[f] = T[r:r + len(dets[f])].tolist()
            r += len(dets[f])
    gp = a.gt or Path("data/gt") / clip / "gt.txt"
    gt = read_mot_gt(gp) if gp.exists() else None
    if gt is None:
        print(f"⚠️  Chưa có GT {gp} -> sequence không dùng để train/đánh giá được")
    info = {"fps": vi.get("fps", 25.0), "width": vi.get("width", 1920), "height": vi.get("height", 1080),
            "n_frames": n, "source": f"team clip {clip}", "license": "nội bộ nhóm", "split": a.split}
    d = write_seq(a.out / a.split / clip, clip, dets, info, gt, H, app, team)
    print(f"✅ {d}")


if __name__ == "__main__":
    main()
