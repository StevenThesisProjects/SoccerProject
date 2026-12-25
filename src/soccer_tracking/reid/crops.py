"""Cắt ảnh cầu thủ từ SoccerNet-GSR để train / đánh giá ReID.

    python -m soccer_tracking.reid.crops --data data/SoccerNetGS --split train valid --out outputs/reid/crops

Mỗi `stride` frame có nhãn, cắt mọi người (player / goalkeeper / referee) cao ≥ `min_h` px, resize 256x128, lưu JPEG:
    <out>/<split>/<SNGS-xxx>/<track_id>_<frame>.jpg
    <out>/<split>/index.csv     path, seq, track_id, frame, role, team, jersey, h, occluded
Danh tính = (video, track_id): nhãn GSR giữ nguyên track_id khi cầu thủ ra khỏi khung rồi quay lại, nên một danh tính
có ảnh ở nhiều lần xuất hiện khác nhau, đúng tình huống ReID phải giải quyết.
`occluded` = bbox bị người khác che > 30 % (vẫn giữ để train, bỏ khi chọn query lúc đánh giá).
Dữ liệu SoccerNet theo NDA: ảnh cắt cũng không được chia sẻ công khai.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..gsr.format import frame_images, image_paths, is_labeled, load_labels, objects_df
from .model import INPUT_HW, crop

ROLES = ("player", "goalkeeper", "referee")


def occlusion(boxes: np.ndarray) -> np.ndarray:
    """Tỉ lệ diện tích mỗi bbox bị bbox khác (đứng gần camera hơn = đáy thấp hơn) che."""
    n = len(boxes)
    occ = np.zeros(n)
    if n < 2:
        return occ
    x1, y1, x2, y2 = boxes.T
    area = np.maximum((x2 - x1) * (y2 - y1), 1e-6)
    iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = iw * ih
    front = y2[None, :] > y2[:, None]          # j che i nếu chân j gần camera hơn
    np.fill_diagonal(inter, 0)
    return np.minimum((inter * front).sum(1) / area, 1.0)


def export_sequence(seq_dir: Path, out_dir: Path, stride: int, min_h: float, quality: int = 92) -> list[dict]:
    data = load_labels(seq_dir / "Labels-GameState.json")
    images = frame_images(data)
    paths = image_paths(seq_dir, images, data)
    obj = objects_df(data)
    obj = obj[obj.role.isin(ROLES)]
    labeled = [i for i, im in enumerate(images) if is_labeled(im)]
    frames = set(labeled[::stride])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    h, w = INPUT_HW
    for f, g in obj[obj.frame_id.isin(frames)].groupby("frame_id"):
        img = cv2.imread(str(paths[f]))
        if img is None:
            continue
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        occ = occlusion(boxes)
        for r, b, o in zip(g.itertuples(index=False), boxes, occ, strict=True):
            if b[3] - b[1] < min_h:
                continue
            p = out_dir / f"{r.track_id}_{f:04d}.jpg"
            cv2.imwrite(str(p), cv2.resize(crop(img, b), (w, h)), [cv2.IMWRITE_JPEG_QUALITY, quality])
            rows.append({"path": f"{seq_dir.name}/{p.name}", "seq": seq_dir.name, "track_id": int(r.track_id),
                         "frame": int(f), "role": r.role, "team": r.team, "jersey": r.jersey,
                         "h": float(b[3] - b[1]), "occluded": bool(o > 0.3)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cắt ảnh cầu thủ SoccerNet-GSR cho ReID")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", nargs="+", default=["train", "valid"])
    ap.add_argument("--out", type=Path, default=Path("outputs/reid/crops"))
    ap.add_argument("--stride", type=int, default=10, help="lấy 1 frame mỗi N frame có nhãn (25 fps)")
    ap.add_argument("--min-h", type=float, default=40.0, help="bỏ người cao < N px (quá nhỏ để nhận dạng)")
    ap.add_argument("--max-seqs", type=int, default=None, help="chỉ lấy N video mỗi split (chạy thử)")
    a = ap.parse_args(argv)
    for split in a.split:
        seqs = sorted(p for p in (a.data / split).iterdir() if (p / "Labels-GameState.json").exists())[: a.max_seqs]
        idx = a.out / split / "index.csv"
        done = set(pd.read_csv(idx).seq) if idx.exists() else set()
        rows = [] if not done else pd.read_csv(idx).to_dict("records")
        for s in tqdm(seqs, desc=f"crops {split}", unit="seq"):
            if s.name in done:
                continue
            rows += export_sequence(s, a.out / split / s.name, a.stride, a.min_h)
            pd.DataFrame(rows).to_csv(idx, index=False)          # ghi sau mỗi video -> chạy lại được khi bị ngắt
        df = pd.DataFrame(rows)
        n_id = df.groupby(["seq", "track_id"]).ngroups if len(df) else 0
        print(f"✅ {split}: {len(df)} ảnh, {n_id} danh tính, {df.seq.nunique() if len(df) else 0} video -> {idx}")


if __name__ == "__main__":
    main()
