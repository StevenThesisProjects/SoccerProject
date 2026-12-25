"""Tính đặc trưng ReID cho MỌI detection của các sequence đã chuẩn bị (gsr/prepare.py) -> reid.npy.

    python -m soccer_tracking.reid.extract --data data/SoccerNetGS --model outputs/reid/reid_r50_v1/best.pt \
        --seqs outputs/soccernet_test/kp_test/seqs/test [--hist]

<seq_dir>/reid.npy  (N_det, D) float16, cùng thứ tự dòng với detections_v2 (như appearance.npy), đã chuẩn hoá L2.
--name reid_v2.npy: tên file đặc trưng (mặc định reid.npy) - để ReID v2 không ghi đè v1 (GNN train trên v1).
--team-name team_emb.npy: với model đa nhiệm (reid/train_mt.py) ghi thêm vector đội (N_det, team_dim) float16 và
        role_prob.npy (N_det, 3) xác suất player / goalkeeper / referee.
--hist: tính luôn appearance.npy (histogram màu áo 48 chiều) nếu chưa có. GNN gnn_real được train CÓ histogram màu,
        nhưng các bộ test (gmc/kp_test) được chuẩn bị không có file này -> lúc test GNN chỉ thấy histogram đều.
Ảnh đọc từ <data>/<split>/<tên seq>/img1 (split, tên lấy từ seqinfo.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ..datasets.seq import _rows_order, seq_dirs
from ..gsr.format import frame_images, image_paths, load_labels
from ..io import load_detections
from .model import crop, embed, embed_team, load_reid


def extract_sequence(seq_dir: Path, data: Path, model, device, half: bool, batch: int = 512, hist: bool = False,
                     overwrite: bool = False, name: str = "reid.npy", team_name: str | None = None) -> dict:
    seq_dir = Path(seq_dir)
    info = json.loads((seq_dir / "seqinfo.json").read_text(encoding="utf-8"))
    out = seq_dir / name
    team_name = team_name if model is not None and hasattr(model, "embed_all") else None
    do_reid = model is not None and (overwrite or not out.exists())
    do_hist = hist and not (seq_dir / "appearance.npy").exists()
    if not do_reid and not do_hist:
        return {"seq": seq_dir.name, "skipped": True}
    raw = Path(data) / info["split"] / info.get("name", seq_dir.name)
    labels = load_labels(raw / "Labels-GameState.json")
    paths = image_paths(raw, frame_images(labels), labels)
    dets, _ = load_detections(seq_dir / "detections_v2.parquet")
    n = int(info["n_frames"])
    order = _rows_order({f: dets.get(f, []) for f in range(n)})
    row_of = {fi: r for r, fi in enumerate(order)}
    dim = model.neck.num_features if model is not None else 0
    E = np.zeros((len(order), dim), np.float16)
    T = np.zeros((len(order), model.team_head[-1].out_features), np.float16) if team_name else None
    R = np.zeros((len(order), model.role_head.out_features), np.float16) if team_name else None
    A = np.zeros((len(order), 48), np.float32) if do_hist else None
    buf, buf_rows = [], []

    def flush():
        if buf:
            if team_name:
                e, t, r = embed_team(model, buf, device, batch, half)
                E[buf_rows], T[buf_rows], R[buf_rows] = e, t, r
            else:
                E[buf_rows] = embed(model, buf, device, batch, half).astype(np.float16)
            buf.clear()
            buf_rows.clear()

    if do_hist:
        from ..appearance import torso_hist
    for f in tqdm(range(n), desc=seq_dir.name, unit="frame", leave=False):
        lst = dets.get(f, [])
        if not lst:
            continue
        img = cv2.imread(str(paths[f]))
        if img is None:
            continue
        for i, d in enumerate(lst):
            r = row_of[(f, i)]
            if do_reid:
                buf.append(crop(img, d.bbox))
                buf_rows.append(r)
            if do_hist:
                A[r] = torso_hist(img, d.bbox)
        if do_reid and len(buf) >= batch:
            flush()
    if do_reid:
        flush()
        np.save(out, E)
        if team_name:
            np.save(seq_dir / team_name, T)
            np.save(seq_dir / "role_prob.npy", R)
    if do_hist:
        np.save(seq_dir / "appearance.npy", A)
    return {"seq": seq_dir.name, "n_dets": len(order), "reid": do_reid, "hist": do_hist}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đặc trưng ReID cho detection của các sequence")
    ap.add_argument("--data", type=Path, required=True, help="thư mục SoccerNetGS (chứa ảnh img1)")
    ap.add_argument("--seqs", nargs="+", required=True, help="thư mục seq hoặc thư mục chứa nhiều seq")
    ap.add_argument("--model", type=Path, default=None, help="checkpoint ReID (bỏ trống + --hist = chỉ tính histogram)")
    ap.add_argument("--hist", action="store_true", help="tính thêm appearance.npy (histogram màu) nếu thiếu")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--name", default="reid.npy", help="tên file đặc trưng ReID trong seq (vd reid_v2.npy)")
    ap.add_argument("--team-name", default=None, help="model đa nhiệm: ghi vector đội ra file này (vd team_emb.npy)")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_reid(a.model, device)[0] if a.model else None
    dirs = seq_dirs(a.seqs)
    print(f"device={device} | {len(dirs)} sequence")
    for d in tqdm(dirs, desc="extract", unit="seq"):
        r = extract_sequence(d, a.data, model, device, device == "cuda", a.batch, a.hist, a.overwrite,
                             a.name, a.team_name)
        tqdm.write(f"  {r}")
    print("✅ xong")


if __name__ == "__main__":
    main()
