"""Sinh video sân bóng tổng hợp với camera pan/zoom và H ground-truth (dùng cho test)."""

from __future__ import annotations

import cv2
import numpy as np

from soccer_tracking.homography.geometry import normalize_h
from soccer_tracking.homography.pitch import PitchTemplate


def camera_H(target, cam_pos=(52.5, 110.0, 35.0), f=900.0, size=(960, 540)) -> np.ndarray:
    """Homography mét -> pixel của camera đặt tại cam_pos nhìn vào target (X, Y, 0)."""
    w, h = size
    # Hệ (X phải, Y xuống trên minimap) + Z hướng XUỐNG đất mới là hệ thuận -> độ cao = Z âm
    C = np.array([cam_pos[0], cam_pos[1], -cam_pos[2]], float)
    tgt = np.array([target[0], target[1], 0.0])
    z = tgt - C
    z /= np.linalg.norm(z)
    up = np.array([0, 0, -1.0])
    x = np.cross(z, up)        # trục phải ảnh
    x /= np.linalg.norm(x)
    y = np.cross(z, x)          # trục xuống ảnh
    R = np.stack([x, y, z])     # world -> cam
    t = -R @ C
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    H = K @ np.c_[R[:, 0], R[:, 1], t]
    return H / H[2, 2]


def texture(pitch: PitchTemplate, ppm: float = 20.0, margin: float = 25.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    W = int((pitch.length + 2 * margin) * ppm)
    Ht = int((pitch.width + 2 * margin) * ppm)
    img = np.zeros((Ht, W, 3), np.uint8)
    img[:] = (40, 120, 50)
    for i in range(0, 20, 2):                              # sọc cỏ
        x0 = int((margin + pitch.length * i / 20) * ppm)
        x1 = int((margin + pitch.length * (i + 1) / 20) * ppm)
        img[:, x0:x1] = (46, 136, 58)
    noise = rng.normal(0, 9, img.shape[:2])                # vân cỏ -> có feature
    noise = cv2.GaussianBlur(noise, (0, 0), 1.2)
    img = np.clip(img.astype(float) + noise[..., None], 0, 255).astype(np.uint8)
    # khán đài / biển quảng cáo ngoài sân: nhiều chi tiết
    yb = int((margin - 3) * ppm)
    stands = rng.integers(0, 255, (yb, W, 3)).astype(np.uint8)
    img[:yb] = cv2.GaussianBlur(stands, (0, 0), 1.5)
    T = np.array([[ppm, 0, margin * ppm], [0, ppm, margin * ppm], [0, 0, 1]])
    for pl in pitch.polylines(step=0.2):
        cv2.polylines(img, [np.int32((pl + margin) * ppm)], False, (235, 235, 235), max(2, int(0.15 * ppm)),
                      cv2.LINE_AA)
    return img, T


def make_video(path, n=40, size=(960, 540), seed=0):
    """Ghi video + trả list H_gt (image -> pitch) và bbox 'cầu thủ' giả mỗi frame."""
    pitch = PitchTemplate()
    tex, T = texture(pitch, seed=seed)
    rng = np.random.default_rng(seed + 1)
    players = rng.uniform([55, 10], [95, 60], (12, 2))
    vel = rng.normal(0, 0.25, (12, 2))
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    H_gt, boxes = [], []
    for t in range(n):
        a = t / max(1, n - 1)
        H_m2img = camera_H((62 + 18 * a, 32 - 2 * a), f=900 + 150 * a, size=size)
        img = cv2.warpPerspective(tex, H_m2img @ np.linalg.inv(T), size, flags=cv2.INTER_LINEAR)
        bb = []
        players += vel
        for p in players:
            u, v = (H_m2img @ np.r_[p, 1])[:2] / (H_m2img @ np.r_[p, 1])[2]
            if 0 <= u < size[0] and 0 <= v < size[1]:
                x1, y1, x2, y2 = u - 6, v - 28, u + 6, v
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (20, 200, 230), -1)
                bb.append((x1, y1, x2, y2))
        wr.write(img)
        H_gt.append(normalize_h(np.linalg.inv(H_m2img)))
        boxes.append(np.array(bb).reshape(-1, 4))
    wr.release()
    return np.array(H_gt), boxes
