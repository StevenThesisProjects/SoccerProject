"""Công cụ click điểm tương ứng frame <-> landmark sân (dùng cho calibration 2.3 và gán nhãn 2.6).

Cửa sổ gồm: [ frame (trái) | minimap landmark (phải) ]
  1. Click một landmark trên MINIMAP (bên phải) để chọn  -> landmark sáng vàng
  2. Click vị trí tương ứng trên FRAME (bên trái)          -> lưu điểm
  Kính lúp x4 hiện ở góc trên-trái frame theo con trỏ để click chính xác.

Phím:  u = xoá điểm vừa click   r = xoá hết   h = bật/tắt overlay template (khi >= 4 điểm)
       [ / ] = landmark trước / sau     Enter hoặc s = xong & lưu     Esc hoặc q = huỷ
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import estimate_homography, reprojection_errors
from .pitch import Minimap, PitchTemplate, draw_template_on_frame

WIN = "soccer-tracking | click landmarks"


class Clicker:
    def __init__(self, frame: np.ndarray, pitch: PitchTemplate | None = None, title: str = "",
                 init_points: list[dict] | None = None, show_overlay: bool = True,
                 max_width: int = 1800, ransac_thresh_m: float = 1.0):
        self.frame = frame
        self.pitch = pitch or PitchTemplate()
        self.title = title
        self.show_overlay = show_overlay
        self.ransac_thresh_m = ransac_thresh_m
        h, w = frame.shape[:2]
        self.mm = Minimap(self.pitch, scale=6, margin=3)
        mm_w, mm_h = self.mm.size
        # bố cục: frame thu nhỏ + minimap cùng chiều cao
        avail = max_width
        self.fs = min(1.0, (avail * 0.72) / w)
        self.fw, self.fh = int(w * self.fs), int(h * self.fs)
        self.ms = self.fh / mm_h * 0.9
        self.mw, self.mh = int(mm_w * self.ms), int(mm_h * self.ms)
        self.names = self.pitch.names
        self.lm_px = self.mm.to_px(self.pitch.xy(self.names)) * self.ms
        self.points: dict[str, tuple[float, float]] = {p["name"]: (p["u"], p["v"]) for p in (init_points or [])}
        self.order: list[str] = [p["name"] for p in (init_points or [])]
        self.sel: int | None = None
        self.cursor = (0, 0)
        self.done: bool | None = None
        self.H = None
        self._fit()

    # ───── state ─────
    def _fit(self):
        self.H, self.err_m, self.inl = None, None, None
        if len(self.points) >= 4:
            names = list(self.points)
            uv = np.array([self.points[n] for n in names])
            xy = self.pitch.xy(names)
            try:
                H, inl = estimate_homography(uv, xy, self.ransac_thresh_m)
                self.H = H
                self.err_m = dict(zip(names, reprojection_errors(H, uv, xy)[0], strict=True))
                self.inl = dict(zip(names, inl, strict=True))
            except Exception:
                pass

    def _rmse(self) -> float:
        return float(np.sqrt(np.mean(np.square(list(self.err_m.values())))))

    def on_mouse(self, event, x, y, flags=None, param=None):
        self.cursor = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < self.fw and y < self.fh:                  # click trên frame
            if self.sel is None:
                return
            name = self.names[self.sel]
            self.points[name] = (x / self.fs, y / self.fs)
            if name in self.order:
                self.order.remove(name)
            self.order.append(name)
            self.sel = None
            self._fit()
        elif x >= self.fw:                               # click trên minimap -> chọn landmark gần nhất
            p = np.array([x - self.fw, y - (self.fh - self.mh) // 2], float)
            d = np.linalg.norm(self.lm_px - p, axis=1)
            i = int(np.argmin(d))
            if d[i] < 25:
                self.sel = i

    def on_key(self, k: int):
        if k in (13, 10, ord("s")):
            self.done = True
        elif k in (27, ord("q")):
            self.done = False
        elif k == ord("u") and self.order:
            self.points.pop(self.order.pop(), None)
            self._fit()
        elif k == ord("r"):
            self.points.clear()
            self.order.clear()
            self._fit()
        elif k == ord("h"):
            self.show_overlay = not self.show_overlay
        elif k in (ord("]"), ord("[")):
            step = 1 if k == ord("]") else -1
            self.sel = 0 if self.sel is None else (self.sel + step) % len(self.names)

    # ───── vẽ ─────
    def render(self) -> np.ndarray:
        img = self.frame
        if self.show_overlay and self.H is not None:
            img = draw_template_on_frame(img, self.H, self.pitch, color=(255, 0, 255), thickness=1)
        view = cv2.resize(img, (self.fw, self.fh), interpolation=cv2.INTER_AREA)
        for name, (u, v) in self.points.items():
            p = (int(u * self.fs), int(v * self.fs))
            bad = self.inl is not None and not self.inl.get(name, True)
            c = (0, 0, 255) if bad else (0, 255, 0)
            cv2.drawMarker(view, p, c, cv2.MARKER_CROSS, 14, 2)
            lbl = name if self.err_m is None else f"{name} {self.err_m[name]:.2f}m"
            cv2.putText(view, lbl, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
        # kính lúp
        cx, cy = self.cursor
        if cx < self.fw and cy < self.fh:
            u, v = cx / self.fs, cy / self.fs
            r = 30
            H0, W0 = self.frame.shape[:2]
            x0, y0 = int(np.clip(u - r, 0, W0 - 2 * r)), int(np.clip(v - r, 0, H0 - 2 * r))
            patch = cv2.resize(self.frame[y0:y0 + 2 * r, x0:x0 + 2 * r], (240, 240), interpolation=cv2.INTER_NEAREST)
            cv2.drawMarker(patch, (int((u - x0) * 4), int((v - y0) * 4)), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
            view[0:240, 0:240] = patch
            cv2.rectangle(view, (0, 0), (240, 240), (255, 255, 255), 1)
        # minimap
        mm = cv2.resize(self.mm.base(), (self.mw, self.mh), interpolation=cv2.INTER_AREA)
        for i, (name, p) in enumerate(zip(self.names, self.lm_px, strict=True)):
            c = (0, 255, 255) if i == self.sel else ((0, 255, 0) if name in self.points else (255, 255, 255))
            cv2.circle(mm, (int(p[0]), int(p[1])), 6 if i == self.sel else 4, c, -1, cv2.LINE_AA)
        panel = np.zeros((self.fh, self.mw, 3), np.uint8)
        oy = (self.fh - self.mh) // 2
        panel[oy:oy + self.mh] = mm
        txt = [self.title,
               f"Landmark: {self.names[self.sel] if self.sel is not None else '(click 1 diem tren minimap)'}",
               f"So diem: {len(self.points)}" + ("" if self.err_m is None else f" | RMSE {self._rmse():.2f} m"),
               "u:undo r:reset h:overlay [ ]:chon  Enter/s:luu  Esc/q:huy"]
        for j, t in enumerate(txt):
            cv2.putText(panel, t, (8, 20 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return np.hstack([view, panel])

    def run(self) -> list[dict] | None:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        while self.done is None:
            cv2.imshow(WIN, self.render())
            k = cv2.waitKey(30) & 0xFF
            if k != 255:
                self.on_key(k)
        cv2.destroyWindow(WIN)
        return self.result() if self.done else None

    def result(self) -> list[dict]:
        out = []
        for name in self.order:
            u, v = self.points[name]
            X, Y = self.pitch.landmarks[name]
            out.append({"name": name, "u": round(float(u), 2), "v": round(float(v), 2), "X": X, "Y": Y})
        return out
