"""Pitch template FIFA (mét) + minimap top-view (Task 2.2).

Hệ toạ độ (khớp docs/schema.md):
    gốc (0, 0) = góc trên-trái minimap = góc cờ phía XA camera, bên TRÁI màn hình
    X: dọc chiều dài sân, 0 -> length (105 m)
    Y: dọc chiều rộng sân, 0 (đường biên dọc phía xa) -> width (68 m, đường biên phía gần camera)

Kích thước theo IFAB Laws of the Game - Law 1 (sân thi đấu quốc tế khuyến nghị 105 x 68 m).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

# Kích thước vạch theo Law 1 (mét) - không phụ thuộc length/width của sân
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
PENALTY_SPOT_DIST = 11.0
CIRCLE_RADIUS = 9.15
CORNER_ARC_RADIUS = 1.0
GOAL_WIDTH = 7.32

TEAM_COLORS_BGR = {0: (60, 60, 230), 1: (230, 160, 40), 2: (30, 30, 30), -1: (200, 200, 200)}


@dataclass
class PitchTemplate:
    length: float = 105.0
    width: float = 68.0
    landmarks: dict[str, tuple[float, float]] = field(init=False)

    def __post_init__(self) -> None:
        self.landmarks = self._build_landmarks()

    # ───────────── landmarks ─────────────
    def _build_landmarks(self) -> dict[str, tuple[float, float]]:
        L, W = self.length, self.width
        cy = W / 2
        pa, ga = PENALTY_AREA_WIDTH / 2, GOAL_AREA_WIDTH / 2
        arc_dy = float(np.sqrt(CIRCLE_RADIUS**2 - (PENALTY_AREA_DEPTH - PENALTY_SPOT_DIST) ** 2))
        lm: dict[str, tuple[float, float]] = {
            # góc sân + đường giữa sân
            "corner_tl": (0.0, 0.0), "corner_tr": (L, 0.0),
            "corner_bl": (0.0, W), "corner_br": (L, W),
            "half_top": (L / 2, 0.0), "half_bottom": (L / 2, W),
            "center": (L / 2, cy),
            "cc_top": (L / 2, cy - CIRCLE_RADIUS), "cc_bottom": (L / 2, cy + CIRCLE_RADIUS),
            "cc_left": (L / 2 - CIRCLE_RADIUS, cy), "cc_right": (L / 2 + CIRCLE_RADIUS, cy),
        }
        for side, x0, sgn in (("l", 0.0, 1.0), ("r", L, -1.0)):
            xpa = x0 + sgn * PENALTY_AREA_DEPTH
            xga = x0 + sgn * GOAL_AREA_DEPTH
            lm.update({
                # vòng cấm: 2 điểm trên đường biên ngang (goal line) + 2 góc trong sân
                f"pa_{side}_top_goal": (x0, cy - pa), f"pa_{side}_top": (xpa, cy - pa),
                f"pa_{side}_bottom": (xpa, cy + pa), f"pa_{side}_bottom_goal": (x0, cy + pa),
                # khu cầu môn (5.5 m)
                f"ga_{side}_top_goal": (x0, cy - ga), f"ga_{side}_top": (xga, cy - ga),
                f"ga_{side}_bottom": (xga, cy + ga), f"ga_{side}_bottom_goal": (x0, cy + ga),
                # chấm phạt đền, giao điểm cung phạt đền với vạch vòng cấm, chân cột dọc
                f"pspot_{side}": (x0 + sgn * PENALTY_SPOT_DIST, cy),
                f"arc_{side}_top": (xpa, cy - arc_dy), f"arc_{side}_bottom": (xpa, cy + arc_dy),
                f"post_{side}_top": (x0, cy - GOAL_WIDTH / 2), f"post_{side}_bottom": (x0, cy + GOAL_WIDTH / 2),
            })
        return lm

    @property
    def names(self) -> list[str]:
        return list(self.landmarks)

    def xy(self, names: Iterable[str]) -> np.ndarray:
        return np.array([self.landmarks[n] for n in names], dtype=np.float64).reshape(-1, 2)

    # ───────────── vạch kẻ (polyline, mét) ─────────────
    def polylines(self, step: float = 0.5, include_corner_arcs: bool = True) -> list[np.ndarray]:
        """Mọi vạch kẻ của sân dưới dạng list polyline (N, 2) mét, lấy mẫu mỗi `step` m."""
        L, W = self.length, self.width
        cy = W / 2
        pa, ga = PENALTY_AREA_WIDTH / 2, GOAL_AREA_WIDTH / 2

        def seg(a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
            t = np.linspace(0, 1, n)[:, None]
            return a + t * (b - a)

        def arc(cx, cy_, r, a0, a1):
            n = max(3, int(np.ceil(abs(a1 - a0) * r / step)) + 1)
            t = np.linspace(a0, a1, n)
            return np.stack([cx + r * np.cos(t), cy_ + r * np.sin(t)], axis=1)

        lines = [
            seg((0, 0), (L, 0)), seg((0, W), (L, W)),          # biên dọc
            seg((0, 0), (0, W)), seg((L, 0), (L, W)),          # biên ngang (goal line)
            seg((L / 2, 0), (L / 2, W)),                       # giữa sân
            arc(L / 2, cy, CIRCLE_RADIUS, 0, 2 * np.pi),       # vòng tròn giữa sân
        ]
        half_angle = np.arccos((PENALTY_AREA_DEPTH - PENALTY_SPOT_DIST) / CIRCLE_RADIUS)
        for x0, sgn in ((0.0, 1.0), (L, -1.0)):
            xpa, xga = x0 + sgn * PENALTY_AREA_DEPTH, x0 + sgn * GOAL_AREA_DEPTH
            lines += [
                seg((x0, cy - pa), (xpa, cy - pa)), seg((xpa, cy - pa), (xpa, cy + pa)),
                seg((xpa, cy + pa), (x0, cy + pa)),
                seg((x0, cy - ga), (xga, cy - ga)), seg((xga, cy - ga), (xga, cy + ga)),
                seg((xga, cy + ga), (x0, cy + ga)),
            ]
            # cung phạt đền (phần ngoài vòng cấm)
            psx = x0 + sgn * PENALTY_SPOT_DIST
            base = 0.0 if sgn > 0 else np.pi
            lines.append(arc(psx, cy, CIRCLE_RADIUS, base - half_angle, base + half_angle))
        if include_corner_arcs:
            r = CORNER_ARC_RADIUS
            lines += [arc(0, 0, r, 0, np.pi / 2), arc(L, 0, r, np.pi / 2, np.pi),
                      arc(L, W, r, np.pi, 1.5 * np.pi), arc(0, W, r, 1.5 * np.pi, 2 * np.pi)]
        return lines

    def sample_points(self, step: float = 0.5) -> np.ndarray:
        """Tất cả điểm trên vạch (M, 2) - dùng cho refine/line residual."""
        return np.concatenate(self.polylines(step=step, include_corner_arcs=False), axis=0)

    def spots(self) -> np.ndarray:
        return self.xy(["center", "pspot_l", "pspot_r"])

    def grid(self, spacing: float = 5.0) -> list[np.ndarray]:
        """Lưới kiểm tra (mét) - dùng để warp lên frame khi kiểm tra H."""
        xs = np.arange(0, self.length + 1e-6, spacing)
        ys = np.arange(0, self.width + 1e-6, spacing)
        lines = [np.stack([np.full(50, x), np.linspace(0, self.width, 50)], 1) for x in xs]
        lines += [np.stack([np.linspace(0, self.length, 80), np.full(80, y)], 1) for y in ys]
        return lines

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return ((xy[:, 0] >= -margin) & (xy[:, 0] <= self.length + margin)
                & (xy[:, 1] >= -margin) & (xy[:, 1] <= self.width + margin))


# ═════════════════════════ Minimap ═════════════════════════
class Minimap:
    """Vẽ sân top-view và điểm / quỹ đạo lên đó.

        mm = Minimap(PitchTemplate(), scale=8)
        img = mm.base()                                   # sân trống
        mm.draw_points(img, XY, team_ids=teams, labels=ids)
        mm.draw_trajectories(img, {tid: XY_array, ...})
    """

    def __init__(self, pitch: PitchTemplate | None = None, scale: float = 8.0, margin: float = 4.0,
                 grass=(48, 128, 56), stripes: bool = True, line_color=(245, 245, 245)):
        self.pitch = pitch or PitchTemplate()
        self.scale, self.margin = float(scale), float(margin)
        self.grass, self.stripes, self.line_color = grass, stripes, line_color
        self.size = (int(round((self.pitch.length + 2 * margin) * scale)),
                     int(round((self.pitch.width + 2 * margin) * scale)))  # (w, h)
        self._base: np.ndarray | None = None

    # toạ độ mét <-> pixel minimap
    def to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (xy + self.margin) * self.scale

    def to_m(self, px) -> np.ndarray:
        return np.asarray(px, float).reshape(-1, 2) / self.scale - self.margin

    @property
    def H_m2px(self) -> np.ndarray:
        """Ma trận 3x3 mét -> pixel minimap (để warpPerspective frame sang top-view)."""
        s, m = self.scale, self.margin
        return np.array([[s, 0, s * m], [0, s, s * m], [0, 0, 1]], float)

    def base(self) -> np.ndarray:
        if self._base is None:
            w, h = self.size
            img = np.zeros((h, w, 3), np.uint8)
            img[:] = self.grass
            if self.stripes:
                n = 14
                for i in range(0, n, 2):
                    x0 = self.to_px([(self.pitch.length * i / n, 0)])[0, 0]
                    x1 = self.to_px([(self.pitch.length * (i + 1) / n, 0)])[0, 0]
                    cv2.rectangle(img, (int(x0), 0), (int(x1), h), tuple(int(c * 1.08) for c in self.grass), -1)
            th = max(1, int(round(self.scale * 0.15)))
            for pl in self.pitch.polylines(step=0.25):
                cv2.polylines(img, [np.round(self.to_px(pl)).astype(np.int32)], False,
                              self.line_color, th, cv2.LINE_AA)
            for p in self.to_px(self.pitch.spots()):
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, th + 1), self.line_color, -1, cv2.LINE_AA)
            self._base = img
        return self._base.copy()

    def draw_points(self, img: np.ndarray, xy, team_ids: Sequence[int] | None = None,
                    labels: Sequence | None = None, radius: int | None = None,
                    color=None) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        r = radius or max(3, int(self.scale * 0.6))
        for i, p in enumerate(self.to_px(xy)):
            if not np.all(np.isfinite(p)):
                continue
            c = color or TEAM_COLORS_BGR.get(int(team_ids[i]) if team_ids is not None else -1,
                                             TEAM_COLORS_BGR[-1])
            cv2.circle(img, (int(p[0]), int(p[1])), r, c, -1, cv2.LINE_AA)
            cv2.circle(img, (int(p[0]), int(p[1])), r, (255, 255, 255), 1, cv2.LINE_AA)
            if labels is not None:
                cv2.putText(img, str(labels[i]), (int(p[0]) + r + 1, int(p[1]) - r),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35 + self.scale / 40, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def draw_trajectories(self, img: np.ndarray, trajs: dict, team_ids: dict | None = None,
                          thickness: int = 2, fade: bool = True) -> np.ndarray:
        """trajs: {track_id: (N, 2) mét}. NaN cắt quỹ đạo thành nhiều đoạn."""
        for tid, xy in trajs.items():
            xy = np.asarray(xy, float).reshape(-1, 2)
            c = np.array(TEAM_COLORS_BGR.get((team_ids or {}).get(tid, -1), TEAM_COLORS_BGR[-1]), float)
            px = self.to_px(xy)
            ok = np.all(np.isfinite(px), axis=1)
            n = len(px)
            for i in range(1, n):
                if ok[i] and ok[i - 1]:
                    a = 0.25 + 0.75 * i / n if fade else 1.0
                    cc = tuple(int(v) for v in (c * a + np.array(self.grass) * (1 - a)))
                    cv2.line(img, tuple(np.int32(px[i - 1])), tuple(np.int32(px[i])), cc, thickness, cv2.LINE_AA)
        return img

    def warp_frame(self, frame: np.ndarray, H_img2m: np.ndarray, alpha: float = 0.6) -> np.ndarray:
        """Chiếu frame xuống top-view theo H rồi phủ lên minimap (kiểm tra H)."""
        w, h = self.size
        top = cv2.warpPerspective(frame, self.H_m2px @ H_img2m, (w, h))
        base = self.base()
        valid = top.sum(axis=2) > 0
        base[valid] = cv2.addWeighted(top, alpha, base, 1 - alpha, 0)[valid]
        return base


# ═════════════════════════ Vẽ template lên frame ═════════════════════════
def project_polylines(polys: Iterable[np.ndarray], H_img2m: np.ndarray) -> list[np.ndarray]:
    """Polyline (mét) -> pixel ảnh qua H^-1; bỏ điểm sau đường chân trời."""
    Hinv = np.linalg.inv(H_img2m)
    out = []
    for pl in polys:
        p = np.c_[pl, np.ones(len(pl))] @ Hinv.T
        ok = p[:, 2] > 1e-9
        uv = np.full((len(pl), 2), np.nan)
        uv[ok] = p[ok, :2] / p[ok, 2:3]
        out.append(uv)
    return out


def draw_template_on_frame(frame: np.ndarray, H_img2m: np.ndarray, pitch: PitchTemplate | None = None,
                           color=(255, 0, 255), thickness: int = 2, grid_spacing: float | None = None,
                           grid_color=(0, 255, 255)) -> np.ndarray:
    """Vẽ vạch sân (và lưới tuỳ chọn) đã chiếu ngược lên frame - kiểm tra H bằng mắt."""
    pitch = pitch or PitchTemplate()
    img = frame.copy()
    h, w = img.shape[:2]
    big = 4 * max(h, w)
    groups = [(pitch.polylines(step=0.25), color, thickness)]
    if grid_spacing:
        groups.insert(0, (pitch.grid(grid_spacing), grid_color, 1))
    for polys, c, th in groups:
        for uv in project_polylines(polys, H_img2m):
            for a, b in zip(uv[:-1], uv[1:], strict=True):
                if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.abs(np.r_[a, b]) < big):
                    cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), c, th, cv2.LINE_AA)
    return img
