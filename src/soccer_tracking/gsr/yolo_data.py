"""Xuất SoccerNet-GSR sang định dạng YOLO để fine-tune detector (người + vai trò).

    python -m soccer_tracking.gsr.yolo_data --data data/SoccerNetGS --out outputs/det/gsr_yolo

Class giữ đúng thứ tự của best.pt (0 ball, 1 goalkeeper, 2 player, 3 referee) để gsr/prepare.py dùng được model mới
mà không phải sửa gì. Không gán nhãn bóng (heatmap không cần, bóng quá nhỏ) và bỏ role "other" (nhân viên, dự bị:
TrackEval không tính họ, nên detector bắt họ chỉ thêm báo nhầm).

Chỉ lấy frame có nhãn người, mỗi `stride` frame (25 fps nên frame liền nhau gần như trùng nhau). Ảnh được hard-link
(cùng ổ đĩa, không tốn chỗ), không được thì copy; với --max-side thì ghi ảnh đã thu nhỏ (nhãn chuẩn hoá nên không đổi):
    <out>/images/<split>/<SNGS-xxx>_<frame>.jpg
    <out>/labels/<split>/<SNGS-xxx>_<frame>.txt      class cx cy w h (chuẩn hoá 0-1)
    <out>/data.yaml
Dữ liệu SoccerNet theo NDA: thư mục này cũng không được chia sẻ công khai.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
from tqdm import tqdm

from .format import frame_images, image_paths, is_labeled, load_labels, objects_df

NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
ROLE_CLASS = {"goalkeeper": 1, "player": 2, "referee": 3}


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _save(src: Path, dst: Path, max_side: int | None) -> None:
    if not max_side:
        _link(src, dst)
        return
    if dst.exists():
        return
    img = cv2.imread(str(src))
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def export_sequence(seq_dir: Path, out: Path, split: str, stride: int, min_h: float = 4.0,
                    max_side: int | None = None) -> tuple[int, int]:
    data = load_labels(seq_dir / "Labels-GameState.json")
    images = frame_images(data)
    paths = image_paths(seq_dir, images, data)
    obj = objects_df(data)
    obj = obj[obj.role.isin(ROLE_CLASS)]
    frames = [i for i, im in enumerate(images) if is_labeled(im)][::stride]
    if not frames:
        return 0, 0
    first = images[frames[0]]
    W, H = first.get("width"), first.get("height")
    if not W or not H:
        H, W = cv2.imread(str(paths[frames[0]])).shape[:2]
    by_frame = dict(tuple(obj.groupby("frame_id")))
    n_box = 0
    for f in frames:
        stem = f"{seq_dir.name}_{f:04d}"
        lines = []
        g = by_frame.get(f)
        if g is not None:
            for r in g.itertuples(index=False):
                x1, y1, x2, y2 = max(0.0, r.x1), max(0.0, r.y1), min(float(W), r.x2), min(float(H), r.y2)
                if x2 - x1 < 1 or y2 - y1 < min_h:
                    continue
                lines.append(f"{ROLE_CLASS[r.role]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        _save(paths[f], out / "images" / split / f"{stem}.jpg", max_side)
        n_box += len(lines)
    return len(frames), n_box


def write_yaml(out: Path, splits: list[str]) -> Path:
    p = out / "data.yaml"
    lines = [f"path: {out.resolve().as_posix()}", f"train: images/{splits[0]}", f"val: images/{splits[-1]}", "names:"]
    lines += [f"  {k}: {v}" for k, v in NAMES.items()]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description="SoccerNet-GSR -> dataset YOLO (fine-tune detector)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/det/gsr_yolo"))
    ap.add_argument("--split", nargs=2, default=["train", "valid"], metavar=("TRAIN", "VAL"))
    ap.add_argument("--stride", type=int, nargs=2, default=[5, 25], metavar=("TRAIN", "VAL"),
                    help="lấy 1 frame mỗi N frame có nhãn, cho train và val")
    ap.add_argument("--max-side", type=int, default=None,
                    help="thu nhỏ ảnh để cạnh dài <= N px (vd 1280, để upload Kaggle nhẹ hơn); mặc định giữ ảnh gốc")
    ap.add_argument("--max-seqs", type=int, default=None, help="chỉ lấy N video mỗi split (chạy thử)")
    a = ap.parse_args(argv)
    for split, stride in zip(a.split, a.stride, strict=True):
        (a.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        seqs = sorted(p for p in (a.data / split).iterdir() if (p / "Labels-GameState.json").exists())[: a.max_seqs]
        n_img = n_box = 0
        for s in tqdm(seqs, desc=f"yolo {split}", unit="seq"):
            i, b = export_sequence(s, a.out, split, stride, max_side=a.max_side)
            n_img, n_box = n_img + i, n_box + b
        print(f"✅ {split}: {len(seqs)} video, {n_img} ảnh, {n_box} bbox")
    print(f"✅ {write_yaml(a.out, a.split)}")


if __name__ == "__main__":
    main()
