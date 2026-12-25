"""Lọc detection của seq SoccerNet bằng đúng bộ lọc của pipeline video (`video_heatmap.filter_dets`), ghi ra seq mới.

Hai bộ lọc (chọn trên valid, rồi mới chấm test):
- `dedup`: hai box người có IoU > dup_iou, hoặc box nhỏ nằm trong box lớn quá dup_ios -> giữ box conf cao hơn
  (YOLO hay ra cùng lúc player + referee/goalkeeper cho một người).
- `off_pitch_m`: chân chiếu lên sân nằm ngoài sân quá N mét (dự bị, ban huấn luyện, trọng tài biên); chỉ frame có H.

Mọi mảng theo dòng detection (appearance, reid, det_team, det_color, reid_v2, team_emb, role_prob) được lọc cùng box, các file
khác (H, seqinfo, sn_frames, gt) chép nguyên. Seq ra dùng thẳng cho scripts/quick_valid.py --seqs.

    python scripts/sn_filter_seqs.py --src outputs/soccernet_test/h_ft_valid/seqs/valid \
        --dst outputs/soccernet_test/h_ft_valid_flt/seqs/valid                       # dedup + ngoài sân 2 m
    python scripts/sn_filter_seqs.py ... --dst ..._dedup/seqs/valid --off-pitch none   # chỉ dedup
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soccer_tracking.datasets.seq import _rows_order, load_seq, seq_dirs  # noqa: E402
from soccer_tracking.io import save_detections  # noqa: E402

_spec = importlib.util.spec_from_file_location("video_heatmap", ROOT / "scripts" / "video_heatmap.py")
vh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vh)

ROW_FILES = ("appearance.npy", "reid.npy", "det_team.npy", "det_color.npy", "reid_v2.npy", "team_emb.npy", "role_prob.npy")


def filter_seq(src: Path, dst: Path, fc: dict) -> dict:
    s = load_seq(src)
    order0 = _rows_order(s.dets_by_frame)
    # đánh dấu dòng gốc của từng detection để lọc mọi mảng theo dòng cùng lúc
    row_of = {id(s.dets_by_frame[f][i]): row for row, (f, i) in enumerate(order0)}
    inp = {"dets": s.dets_by_frame, "H": s.H}
    st = vh.filter_dets(inp, fc)
    keep_rows = np.array([row_of[id(d)] for f in sorted(inp["dets"]) for d in inp["dets"][f]], int)
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and p.name not in ROW_FILES and not p.name.startswith("detections_v2"):
            shutil.copy2(p, dst / p.name)
    meta = json.loads((src / "detections_v2.meta.json").read_text(encoding="utf-8")) \
        if (src / "detections_v2.meta.json").exists() else {}
    for lst in inp["dets"].values():
        for k, d in enumerate(lst):
            d.det_id = k
    save_detections(inp["dets"], dst / "detections_v2.parquet",
                    {**{k: v for k, v in meta.items() if k in ("n_frames", "source")}, "n_frames": s.n_frames,
                     "filter": {**fc, **st}})
    for name in ROW_FILES:
        if (src / name).exists():
            A = np.load(src / name)
            np.save(dst / name, A[keep_rows])
    return {"seq": src.name, **st}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Lọc box trùng / ngoài sân cho seq SoccerNet (giống pipeline video)")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--dup-iou", type=float, default=0.6)
    ap.add_argument("--dup-ios", type=float, default=0.85)
    ap.add_argument("--off-pitch", default="2.0", help="mét ngoài sân; 'none' = tắt")
    a = ap.parse_args(argv)
    fc = {"dedup": not a.no_dedup, "dup_iou": a.dup_iou, "dup_ios": a.dup_ios,
          "off_pitch_m": None if str(a.off_pitch).lower() == "none" else float(a.off_pitch)}
    rows = [filter_seq(d, a.dst / d.name, fc) for d in seq_dirs([a.src])]
    tot = {k: sum(r[k] for r in rows) for k in ("n_before", "dup", "off_pitch", "n_after")}
    print(json.dumps({"filter": fc, "total": tot}, ensure_ascii=False))
    (a.dst / "filter_stats.json").write_text(json.dumps({"filter": fc, "total": tot, "seqs": rows}, indent=1),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
