"""Màu Lab vùng thân áo của từng detection trong seq SoccerNet -> <seq>/det_color.npy (dùng cho quick_valid --team-tracklet).

Cùng hàm `team/color_roles.torso_lab` với pipeline video. Ảnh đọc từ <data>/<split>/<seq>/img1/<frame+1:06d>.jpg.
Chỉ cần CPU; bỏ qua seq đã có det_color.npy (thêm --force để tính lại).

    python scripts/sn_det_color.py --data data/SoccerNetGS --seqs outputs/soccernet_test/h_ft_valid/seqs/valid
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soccer_tracking.datasets.seq import _rows_order, load_seq, seq_dirs  # noqa: E402
from soccer_tracking.team.color_roles import DIM, torso_lab  # noqa: E402


def color_seq(job) -> str:
    d, data, force = Path(job[0]), Path(job[1]), job[2]
    out = d / "det_color.npy"
    if out.exists() and not force:
        return f"{d.name}: đã có"
    s = load_seq(d)
    split = json.loads((d / "seqinfo.json").read_text(encoding="utf-8")).get("split", d.parent.name)
    img_dir = data / split / d.name / "img1"
    order = _rows_order(s.dets_by_frame)
    F = np.zeros((len(order), DIM), np.float32)
    rows_by_f: dict[int, list[int]] = {}
    for r, (f, _) in enumerate(order):
        rows_by_f.setdefault(f, []).append(r)
    for f, rows in rows_by_f.items():
        img = cv2.imread(str(img_dir / f"{f + 1:06d}.jpg"))
        if img is None:
            continue
        for r in rows:
            F[r] = torso_lab(img, s.dets_by_frame[f][order[r][1]].bbox)
    np.save(out, F)
    return f"{d.name}: {len(F)} box"


def main(argv=None):
    ap = argparse.ArgumentParser(description="det_color.npy (màu Lab vùng áo) cho seq SoccerNet")
    ap.add_argument("--data", type=Path, default=Path("data/SoccerNetGS"))
    ap.add_argument("--seqs", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(color_seq, [(str(d), str(a.data), a.force) for d in seq_dirs([a.seqs])]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
