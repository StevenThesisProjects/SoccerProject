"""Sinh dataset GIẢ đúng định dạng SoccerNet-GSR từ mô phỏng (sim/) - để test pipeline 3 bước khi chưa tải
dữ liệu thật. KHÔNG dùng số liệu này trong báo cáo.

    python -m soccer_tracking.gsr.synthetic --out outputs/soccernet_test/_synthetic_data --split valid --n 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..sim.scene import SimConfig, simulate
from .format import ROLE_TO_CATEGORY, SPLITS, ours_to_sn

_CLS_TO_ROLE = {1: "goalkeeper", 2: "player", 3: "referee"}


def _proj(H, uv):
    p = np.c_[uv, np.ones(len(uv))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _pitch_texture(S: float = 8.0, margin: float = 30.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ảnh mặt sân nhìn từ trên (cỏ có sọc + vân nhiễu + vạch trắng) và ma trận T: mét (dự án) -> pixel texture."""
    rng = np.random.default_rng(seed)
    w, h = int((105 + 2 * margin) * S), int((68 + 2 * margin) * S)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.0)
    g = (110 + 18 * noise).clip(0, 255)
    tex = np.dstack([0.45 * g, g, 0.4 * g]).astype(np.uint8)
    for k in range(14):                                     # sọc cỏ
        x0 = int((margin + k * 7.5) * S)
        if k % 2:
            tex[:, x0:x0 + int(7.5 * S)] = (tex[:, x0:x0 + int(7.5 * S)] * 0.88).astype(np.uint8)
    T = np.array([[S, 0, margin * S], [0, S, margin * S], [0, 0, 1.0]])

    def P(x, y):
        return int(round((x + margin) * S)), int(round((y + margin) * S))

    wl, th = (235, 235, 235), max(1, int(0.12 * S))
    cv2.rectangle(tex, P(0, 0), P(105, 68), wl, th)
    cv2.line(tex, P(52.5, 0), P(52.5, 68), wl, th)
    cv2.circle(tex, P(52.5, 34), int(9.15 * S), wl, th)
    for x0, x1 in ((0, 16.5), (105, 88.5)):
        cv2.rectangle(tex, P(x0, 13.84), P(x1, 54.16), wl, th)
        cv2.rectangle(tex, P(x0, 24.84), P(x0 + (5.5 if x0 == 0 else -5.5), 43.16), wl, th)
    stands = (rng.integers(40, 200, (h, w, 3))).astype(np.uint8)       # khán đài: vân ngẫu nhiên ngoài sân
    out = np.ones((h, w), bool)
    out[P(0, -4)[1]:P(0, 72)[1], P(-4, 0)[0]:P(109, 0)[0]] = False
    tex[out] = stands[out]
    return tex, T


def render_images(sim, img_dir: Path, quality: int = 85) -> None:
    """img1/000001.jpg...: mặt sân chiếu theo camera mô phỏng + cầu thủ là hình chữ nhật màu theo đội."""
    img_dir.mkdir(parents=True, exist_ok=True)
    tex, T = _pitch_texture(seed=sim.cfg.seed)
    W, Hh = sim.cfg.size
    colors = {0: (40, 40, 220), 1: (230, 230, 230), 2: (20, 20, 20)}
    gt = sim.gt
    for f in range(sim.cfg.n_frames):
        M = np.linalg.inv(sim.H_per_frame[f]) @ np.linalg.inv(T)       # texture px -> mét -> ảnh
        img = cv2.warpPerspective(tex, M, (W, Hh), flags=cv2.INTER_LINEAR, borderValue=(90, 90, 90))
        rows = gt[gt[:, 0] == f]
        for r in rows[np.argsort(rows[:, 5])]:                          # vẽ người xa trước, gần sau
            x1, y1, x2, y2 = map(int, r[2:6])
            cv2.rectangle(img, (x1, y1), (x2, y2), colors.get(int(r[6]), (0, 200, 255)), -1)
        cv2.imwrite(str(img_dir / f"{f + 1:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def write_fake_sequence(sim, seq_dir: Path, split: str, seq_num: int, with_images: bool = False) -> Path:
    cfg = sim.cfg
    sid = SPLITS.index(split) + 1
    W, Hh = cfg.size
    images = [{"is_labeled": True, "image_id": f"{sid}{seq_num:03d}{f + 1:06d}", "file_name": f"{f + 1:06d}.jpg",
               "height": Hh, "width": W, "has_labeled_person": True, "has_labeled_pitch": True,
               "has_labeled_camera": True} for f in range(cfg.n_frames)]
    anns = []
    for k, row in enumerate(sim.gt):
        f, tid, x1, y1, x2, y2, team, cls, vis = row
        f, tid, team, cls = int(f), int(tid), int(team), int(cls)
        role = _CLS_TO_ROLE.get(cls, "player")
        Hf = sim.H_per_frame[f]
        bl, bm, br = ours_to_sn(_proj(Hf, np.array([[x1, y2], [(x1 + x2) / 2, y2], [x2, y2]])))
        anns.append({
            "id": f"{sid}{seq_num:03d}{k:06d}", "image_id": images[f]["image_id"], "track_id": tid,
            "supercategory": "object", "category_id": ROLE_TO_CATEGORY[role],
            "attributes": {"role": role, "jersey": str(tid % 30 + 1) if role == "player" else None,
                           "team": None if role == "referee" else ("left" if team == 0 else "right")},
            "bbox_image": {"x": float(x1), "y": float(y1), "x_center": float((x1 + x2) / 2),
                           "y_center": float((y1 + y2) / 2), "w": float(x2 - x1), "h": float(y2 - y1)},
            "bbox_pitch": {"x_bottom_left": float(bl[0]), "y_bottom_left": float(bl[1]),
                           "x_bottom_middle": float(bm[0]), "y_bottom_middle": float(bm[1]),
                           "x_bottom_right": float(br[0]), "y_bottom_right": float(br[1])},
        })
    data = {"info": {"version": "1.3-synthetic", "name": seq_dir.name, "id": f"{seq_num:03d}", "im_dir": "img1",
                     "frame_rate": int(cfg.fps), "seq_length": cfg.n_frames},
            "images": images, "annotations": anns,
            "categories": [{"id": v, "name": k, "supercategory": "object"} for k, v in ROLE_TO_CATEGORY.items()]}
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "Labels-GameState.json").write_text(json.dumps(data), encoding="utf-8")
    if with_images:
        render_images(sim, seq_dir / "img1")
    return seq_dir


def make_fake_dataset(root: Path, split: str = "valid", n: int = 3, n_frames: int = 300, seed0: int = 900,
                      images: bool = False) -> Path:
    for i in range(n):
        sim = simulate(SimConfig(n_frames=n_frames, seed=seed0 + i, compact=0.7))
        write_fake_sequence(sim, Path(root) / split / f"SNGS-{seed0 + i:03d}", split, seed0 + i, images)
    return Path(root)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--images", action="store_true", help="vẽ thêm img1/*.jpg để thử h-mode gmc")
    a = ap.parse_args(argv)
    print(make_fake_dataset(a.out, a.split, a.n, a.frames, images=a.images))


if __name__ == "__main__":
    main()
