"""Chuyển dataset tracking công khai (định dạng MOTChallenge) -> sequence chuẩn của repo (Task 3.9 bước 3).

Hỗ trợ:
  * SportsMOT (Cui et al., ICCV 2023) - CC BY-NC 4.0, tải qua CodaLab (phải đăng ký + đồng ý điều khoản,
    KHÔNG phân phối lại). Chỉ lấy video bóng đá: splits_txt/football.txt.
  * SoccerNet-Tracking (Cioppa et al., CVPRW 2022) - tải bằng `pip install SoccerNet`
    (SoccerNetDownloader(...).downloadDataTask(task="tracking", split=[...])). Đọc điều khoản trên soccer-net.org.
Cả hai đều chỉ dùng cho mục đích học thuật, phi thương mại -> ghi trong seqinfo.json["license"].

    python -m soccer_tracking.datasets.convert_mot --src /data/sportsmot/dataset/train --out data/seqs/sportsmot/train \
        --source SportsMOT --license "CC BY-NC 4.0" --only-list /data/sportsmot/splits_txt/football.txt --appearance

Dataset công khai không có detections của YOLO nhóm và không có homography:
  * detections: dùng det/det.txt nếu có (--use-det), ngược lại SINH từ GT (nhiễu bbox, mất detection khi
    visibility thấp, false positive) cho giống output detector.
  * H: không có -> node/edge GNN không có toạ độ sân (cờ has_xy = 0). Model vẫn train chung được.
"""

from __future__ import annotations

import argparse
import configparser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..types import Detection
from .seq import read_mot_gt, write_seq


def read_seqinfo(seq: Path) -> dict:
    cp = configparser.ConfigParser()
    cp.read(seq / "seqinfo.ini")
    s = cp["Sequence"]
    return {"fps": float(s.get("frameRate", 25)), "width": int(s.get("imWidth", 1920)),
            "height": int(s.get("imHeight", 1080)), "n_frames": int(s.get("seqLength", 0)),
            "im_dir": s.get("imDir", "img1"), "im_ext": s.get("imExt", ".jpg")}


def synth_dets(gt: pd.DataFrame, n_frames: int, size, rng, fn_rate=0.04, fp_per_frame=0.4, box_noise=0.03):
    W, Hh = size
    out = {f: [] for f in range(n_frames)}
    for f, g in gt.groupby("frame_id"):
        if f >= n_frames:
            continue
        for _, r in g.iterrows():
            vis = float(r.get("vis", 1.0))
            if (vis < 0.3 and rng.random() < 0.8) or rng.random() < fn_rate:
                continue
            h = r.y2 - r.y1
            b = np.array([r.x1, r.y1, r.x2, r.y2]) + rng.normal(0, box_noise * h * (1 + (1 - vis)), 4)
            conf = float(np.clip(rng.beta(8, 1.5) * (0.35 + 0.65 * vis ** 1.5), 0, 0.99))
            if conf >= 0.1:
                out[f].append(Detection(f, tuple(map(float, b)), conf, 2, "player"))
        hs = (g.y2 - g.y1).to_numpy()
        for _ in range(rng.poisson(fp_per_frame)):
            h = float(rng.choice(hs)) if len(hs) else 80.0
            x, y = rng.uniform(0, W - h * 0.4), rng.uniform(Hh * 0.2, Hh - h)
            out[f].append(Detection(f, (x, y, x + 0.4 * h, y + h), float(rng.uniform(0.1, 0.45)), 2, "player"))
    return out


def read_det_txt(path: Path, n_frames: int):
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {f: [] for f in range(n_frames)}
    for row in a:
        f = int(row[0]) - 1
        if 0 <= f < n_frames:
            x, y, w, h, c = row[2:7]
            out[f].append(Detection(f, (x, y, x + w, y + h), float(np.clip(c if c <= 1 else c / 100, 0, 1)), 2,
                                    "player"))
    return out


def convert(seq: Path, out: Path, source: str, license_: str, split: str, use_det: bool, appearance: bool,
            seed: int = 0) -> Path:
    info = read_seqinfo(seq)
    gt = read_mot_gt(seq / "gt" / "gt.txt")
    n = info["n_frames"] or int(gt.frame_id.max()) + 1
    rng = np.random.default_rng(seed)
    dets = read_det_txt(seq / "det" / "det.txt", n) if use_det and (seq / "det" / "det.txt").exists() \
        else synth_dets(gt, n, (info["width"], info["height"]), rng)
    app = None
    if appearance:
        from ..appearance import DIM, torso_hist
        app = {}
        imgs = sorted((seq / info["im_dir"]).glob(f"*{info['im_ext']}"))
        for f in range(n):
            img = cv2.imread(str(imgs[f])) if f < len(imgs) else None
            app[f] = np.array([torso_hist(img, d.bbox) if img is not None else np.full(DIM, 1 / DIM)
                               for d in dets[f]], np.float32).reshape(-1, DIM)
    meta = {"fps": info["fps"], "width": info["width"], "height": info["height"], "n_frames": n,
            "source": source, "license": license_, "split": split, "orig_path": str(seq),
            "detections": "det.txt" if use_det and (seq / "det" / "det.txt").exists() else "synthetic-from-gt"}
    return write_seq(out / seq.name, seq.name, dets, meta, gt, None, app, None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="MOTChallenge-format dataset -> seq chuẩn")
    ap.add_argument("--src", type=Path, required=True, help="thư mục chứa các sequence (mỗi seq có gt/gt.txt)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", default="SportsMOT")
    ap.add_argument("--license", dest="license_", default="CC BY-NC 4.0 (kiểm tra lại điều khoản)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--only-list", type=Path, default=None, help="file danh sách tên seq cần lấy (vd football.txt)")
    ap.add_argument("--use-det", action="store_true", help="dùng det/det.txt nếu có")
    ap.add_argument("--appearance", action="store_true", help="tính histogram màu áo từ img1/")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    names = None
    if a.only_list:
        names = {x.strip() for x in a.only_list.read_text(encoding="utf-8").split() if x.strip()}
    seqs = [p for p in sorted(a.src.iterdir()) if (p / "gt" / "gt.txt").exists() and (names is None or p.name in names)]
    for i, s in enumerate(seqs[: a.limit]):
        d = convert(s, a.out, a.source, a.license_, a.split, a.use_det, a.appearance, seed=i)
        print(f"✅ {d}")


if __name__ == "__main__":
    main()
