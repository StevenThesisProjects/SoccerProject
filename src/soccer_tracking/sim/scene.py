"""Mô phỏng trận đấu + camera broadcast + detector có lỗi -> chuỗi tracking CÓ ground-truth.

Mục đích: tune tham số tracker và pretrain/kiểm thử GNN khi nhóm CHƯA có GT tracking thật (Task 7.2).
KHÔNG thay thế đánh giá trên clip thật - mọi số liệu từ mô phỏng phải ghi rõ "synthetic".

Mô hình:
  * 22 cầu thủ (đội hình 4-4-2, khối đội dịch theo bóng, 1–2 người gần bóng lao vào bóng) + trọng tài
  * động lực học: lò xo về vị trí mục tiêu + nhiễu, giới hạn gia tốc 5 m/s² và vận tốc 6–9 m/s
  * camera: đặt cố định cao ~25 m, sau đường biên gần ~30 m, pan/tilt bám bóng, zoom thay đổi chậm
  * detector: nhiễu bbox, mất detection khi bị che (theo độ che khuất), conf thấp khi bị che,
    false positive (ngẫu nhiên + box một phần chồng lên cầu thủ)
  * "màu áo": histogram 48 bin theo đội/vai trò + nhiễu + trộn màu người che phía trước
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..homography.geometry import normalize_h
from ..types import Detection

CLASS_IDS = {"goalkeeper": 1, "player": 2, "referee": 3}
FORMATION_442 = [(4, 34), (18, 10), (16, 26), (16, 42), (18, 58), (34, 12), (32, 28), (32, 40), (34, 56),
                 (46, 26), (46, 42)]  # (X, Y) đội 0 phòng ngự bên trái; GK là phần tử đầu


@dataclass
class SimConfig:
    n_frames: int = 500
    fps: float = 25.0
    size: tuple[int, int] = (1920, 1080)
    seed: int = 0
    cam_pos: tuple[float, float, float] = (52.5, 98.0, 25.0)   # sau biên gần 30 m, cao 25 m
    f_range: tuple[float, float] = (1700.0, 2400.0)              # cầu thủ cao ~40–80 px như test_video
    zoom_period_s: float = 25.0
    cam_smooth: float = 0.04
    fn_rate: float = 0.03
    fp_per_frame: float = 0.5
    occl_hide: float = 0.3          # visibility < ngưỡng -> phần lớn bị mất detection
    box_noise: float = 0.03         # σ nhiễu mỗi cạnh bbox, tỉ lệ theo chiều cao
    app_noise: float = 0.25
    max_speed: tuple[float, float] = (6.0, 9.0)
    n_app_bins: int = 48
    compact: float = 1.0            # < 1: đội hình co cụm hơn -> nhiều che khuất/đổi ID hơn
    n_chasers: tuple[int, int] = (1, 3)


@dataclass
class SimSequence:
    cfg: SimConfig
    dets_by_frame: dict[int, list[Detection]]
    det_gt_id: dict[int, list[int]]          # gt id cho từng detection (-1 = false positive)
    det_team: dict[int, list[int]]           # đội thật của detection (-1 FP, 2 trọng tài)
    appearance: dict[int, np.ndarray]        # (N_det, D)
    gt: np.ndarray                           # (K, 9) MOT: frame(0-based), id, x1, y1, x2, y2, team, cls, vis
    H_per_frame: np.ndarray                  # (N, 3, 3) image -> pitch
    pitch_xy: np.ndarray = field(repr=False, default=None)   # (N, P, 2) vị trí thật


class _Camera:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        C = cfg.cam_pos
        self.C = np.array([C[0], C[1], -C[2]], float)    # Z hướng xuống đất -> độ cao là Z âm

    def P(self, target, f):
        w, h = self.cfg.size
        tgt = np.array([target[0], target[1], 0.0])
        z = tgt - self.C
        z /= np.linalg.norm(z)
        x = np.cross(z, np.array([0, 0, -1.0]))
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        return K @ np.c_[R, -R @ self.C]


def _proj(P, X):
    p = np.c_[X, np.ones(len(X))] @ P.T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def simulate(cfg: SimConfig | None = None) -> SimSequence:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    N, dt = cfg.n_frames, 1.0 / cfg.fps
    W, Hh = cfg.size

    # ───── người chơi ─────
    base, team, role = [], [], []
    for t in (0, 1):
        for k, (x, y) in enumerate(FORMATION_442):
            base.append((x if t == 0 else 105 - x, y if t == 0 else 68 - y))
            team.append(t)
            role.append("goalkeeper" if k == 0 else "player")
    base.append((52.5, 30.0))
    team.append(2)
    role.append("referee")
    base = np.array(base, float)
    team = np.array(team)
    P_n = len(base)
    pos = base + rng.normal(0, 2, base.shape)
    vel = np.zeros_like(pos)
    vmax = rng.uniform(*cfg.max_speed, P_n)
    height = rng.uniform(1.72, 1.92, P_n)
    wander = rng.normal(0, 3, base.shape)

    # ───── màu áo (prototype histogram) ─────
    D = cfg.n_app_bins

    def proto(peaks):
        v = np.full(D, 0.2)
        for p in peaks:
            v[p % D] += 6.0
            v[(p + 1) % D] += 2.0
        return v / v.sum()

    cols = rng.choice(D, 10, replace=False)
    protos = {("player", 0): proto(cols[0:2]), ("player", 1): proto(cols[2:4]),
              ("goalkeeper", 0): proto(cols[4:6]), ("goalkeeper", 1): proto(cols[6:8]),
              ("referee", 2): proto(cols[8:10])}
    P_proto = np.array([protos[(r, t)] for r, t in zip(role, team, strict=True)])

    # ───── bóng ─────
    ball = np.array([52.5, 34.0])
    way = ball.copy()
    pause = 0
    ball_speed = 12.0

    cam = _Camera(cfg)
    cam_tgt = ball.copy()
    gt_rows, H_all, xy_all = [], [], []
    dets_by_frame, det_gt, det_team, apps = {}, {}, {}, {}

    for fr in range(N):
        # bóng: chạy tới waypoint, nghỉ, rồi "chuyền" tới gần một cầu thủ
        if pause > 0:
            pause -= 1
        else:
            d = way - ball
            n = np.linalg.norm(d)
            if n < ball_speed * dt:
                ball = way.copy()
                pause = int(rng.uniform(0.3, 1.5) * cfg.fps)
                j = rng.integers(0, 22)
                way = np.clip(pos[j] + rng.normal(0, 5, 2), [3, 3], [102, 65])
                ball_speed = rng.uniform(8, 18)
            else:
                ball = ball + d / n * ball_speed * dt
        # mục tiêu từng người
        shift = np.array([(ball[0] - 52.5) * 0.55, (ball[1] - 34) * 0.25])
        block = np.array([52.5 + shift[0], 34 + shift[1]])
        tgt = block + (base - [52.5, 34]) * cfg.compact + wander
        tgt[0] = [4 + 0.05 * (ball[0] - 4), 34 + 0.2 * (ball[1] - 34)]            # GK đội 0
        tgt[11] = [101 - 0.05 * (101 - ball[0]), 34 + 0.2 * (ball[1] - 34)]      # GK đội 1
        tgt[-1] = ball + np.array([-8.0, -6.0])                                  # trọng tài
        for t in (0, 1):
            idx = np.where((team == t) & (np.array(role) == "player"))[0]
            near = idx[np.argsort(np.linalg.norm(pos[idx] - ball, axis=1))[: rng.integers(*cfg.n_chasers)]]
            tgt[near] = ball + rng.normal(0, 1.0, (len(near), 2))
        if fr % int(cfg.fps * 3) == 0:
            wander = 0.85 * wander + rng.normal(0, 2.5, base.shape)
        acc = 1.8 * (tgt - pos) - 1.6 * vel + rng.normal(0, 1.5, pos.shape)
        an = np.linalg.norm(acc, axis=1, keepdims=True)
        acc = acc / np.maximum(an / 5.0, 1.0)
        vel = vel + acc * dt
        vn = np.linalg.norm(vel, axis=1)
        vel = vel / np.maximum(vn / vmax, 1.0)[:, None]
        pos = np.clip(pos + vel * dt, [-2, -2], [107, 70])
        xy_all.append(pos.copy())

        # camera
        cam_tgt = (1 - cfg.cam_smooth) * cam_tgt + cfg.cam_smooth * np.array([ball[0], 0.5 * ball[1] + 0.5 * 30])
        f = np.interp(0.5 + 0.5 * np.sin(2 * np.pi * fr / (cfg.zoom_period_s * cfg.fps) + cfg.seed),
                      [0, 1], cfg.f_range)
        P = cam.P(cam_tgt, f)
        Hm2i = P[:, [0, 1, 3]]
        H_all.append(normalize_h(np.linalg.inv(Hm2i)))

        foot, depth = _proj(P, np.c_[pos, np.zeros(P_n)])
        head, _ = _proj(P, np.c_[pos, -height])
        hpx = foot[:, 1] - head[:, 1]
        wpx = 0.38 * hpx
        boxes = np.c_[foot[:, 0] - wpx / 2, head[:, 1], foot[:, 0] + wpx / 2, foot[:, 1]]
        inside = (boxes[:, 2] > 0) & (boxes[:, 0] < W) & (boxes[:, 3] > 0) & (boxes[:, 1] < Hh) & (depth > 0)
        clip = np.c_[np.clip(boxes[:, [0, 2]], 0, W), np.clip(boxes[:, [1, 3]], 0, Hh)][:, [0, 2, 1, 3]]
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        carea = np.clip(clip[:, 2] - clip[:, 0], 0, None) * np.clip(clip[:, 3] - clip[:, 1], 0, None)
        inside &= carea / np.maximum(area, 1e-6) > 0.5
        # che khuất: người gần camera hơn (depth nhỏ) che người xa
        vis = np.ones(P_n)
        occluder = np.full(P_n, -1)
        order = np.argsort(depth)
        for a_i, i in enumerate(order):
            if not inside[i]:
                continue
            for j in order[:a_i]:
                if not inside[j]:
                    continue
                ix = max(0, min(clip[i, 2], clip[j, 2]) - max(clip[i, 0], clip[j, 0]))
                iy = max(0, min(clip[i, 3], clip[j, 3]) - max(clip[i, 1], clip[j, 1]))
                occ = ix * iy / max(carea[i], 1e-6)
                if 1 - occ < vis[i]:
                    vis[i], occluder[i] = 1 - occ, j
        for i in np.where(inside)[0]:
            r = role[i]
            gt_rows.append([fr, i + 1, *clip[i], team[i], CLASS_IDS[r], vis[i]])

        dets, gids, tms, ap = [], [], [], []
        for i in np.where(inside)[0]:
            v = vis[i]
            if (v < cfg.occl_hide and rng.random() < 0.85) or rng.random() < cfg.fn_rate:
                continue
            h = clip[i, 3] - clip[i, 1]
            noise = rng.normal(0, cfg.box_noise * h * (1 + 1.5 * (1 - v)), 4)
            b = clip[i] + noise
            if b[2] - b[0] < 2 or b[3] - b[1] < 4:
                continue
            conf = float(np.clip(rng.beta(8, 1.5) * (0.35 + 0.65 * v ** 1.5), 0.0, 0.99))
            if conf < 0.1:
                continue
            a = (1 - cfg.app_noise) * P_proto[i] + cfg.app_noise * rng.dirichlet(np.ones(D))
            if occluder[i] >= 0 and v < 0.9:
                a = v * a + (1 - v) * P_proto[occluder[i]]
            dets.append(Detection(fr, tuple(float(x) for x in b), conf, CLASS_IDS[role[i]], role[i]))
            gids.append(i + 1)
            tms.append(int(team[i]))
            ap.append(a / a.sum())
        # false positives
        for _ in range(rng.poisson(cfg.fp_per_frame)):
            if rng.random() < 0.3 and len(dets):
                k = rng.integers(len(dets))
                b0 = np.array(dets[k].bbox)
                hh = (b0[3] - b0[1]) * rng.uniform(0.4, 0.7)
                b = np.array([b0[0] + rng.normal(0, 3), b0[1] + rng.uniform(0, hh), b0[2] + rng.normal(0, 3),
                              b0[1] + rng.uniform(0, hh) + hh])
            else:
                X = np.array([[rng.uniform(0, 105), rng.uniform(0, 68), 0]])
                ft, dpt = _proj(P, X)
                hd, _ = _proj(P, X - [0, 0, 1.8])
                if dpt[0] <= 0 or not (0 < ft[0, 0] < W and 0 < ft[0, 1] < Hh):
                    continue
                hh = ft[0, 1] - hd[0, 1]
                b = np.array([ft[0, 0] - 0.19 * hh, hd[0, 1], ft[0, 0] + 0.19 * hh, ft[0, 1]])
            dets.append(Detection(fr, tuple(float(x) for x in b), float(rng.uniform(0.1, 0.45)), 2, "player"))
            gids.append(-1)
            tms.append(-1)
            ap.append(rng.dirichlet(np.ones(D)))
        for k, d in enumerate(dets):
            d.det_id = k
        dets_by_frame[fr] = dets
        det_gt[fr] = gids
        det_team[fr] = tms
        apps[fr] = np.array(ap, float).reshape(-1, D)

    return SimSequence(cfg, dets_by_frame, det_gt, det_team, apps, np.array(gt_rows, float),
                       np.array(H_all), np.array(xy_all))
