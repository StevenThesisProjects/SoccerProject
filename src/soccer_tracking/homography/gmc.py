"""Global Motion Compensation - ước lượng chuyển động camera giữa 2 frame (Task 2.4).

Camera broadcast chủ yếu xoay (pan/tilt) + zoom quanh một tâm cố định -> chuyển động giữa 2 frame
là một homography M cho TOÀN ảnh (không chỉ mặt sân). Vùng phải loại khỏi feature:
  * cầu thủ / trọng tài / bóng (vật chuyển động riêng)  -> bbox từ detections
  * overlay tĩnh trên màn hình (tỉ số, logo đài)         -> `overlay_rects` trong config

Quy ước: `estimate(ref, cur)` trả M ánh xạ pixel của `cur` -> pixel của `ref`,
nên H_cur = H_ref · M  (H: image -> pitch).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionResult:
    M: np.ndarray | None      # 3x3, cur -> ref (pixel ảnh gốc); None nếu thất bại
    n_inliers: int
    n_matches: int

    @property
    def ok(self) -> bool:
        return self.M is not None

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_matches if self.n_matches else 0.0


def build_mask(shape_hw: tuple[int, int], boxes=None, overlay_rects=None, pad: int = 8,
               scale: float = 1.0, border: int = 8) -> np.ndarray:
    """Mask uint8 (255 = được dùng làm feature) ở độ phân giải đã thu nhỏ `scale`.

    boxes, overlay_rects: (N, 4) x1, y1, x2, y2 theo pixel ảnh GỐC.
    """
    h, w = int(round(shape_hw[0] * scale)), int(round(shape_hw[1] * scale))
    m = np.full((h, w), 255, np.uint8)
    for rects, p in ((boxes, pad), (overlay_rects, 0)):
        if rects is None:
            continue
        for x1, y1, x2, y2 in np.asarray(rects, float).reshape(-1, 4):
            cv2.rectangle(m, (int((x1 - p) * scale), int((y1 - p) * scale)),
                          (int((x2 + p) * scale), int((y2 + p) * scale)), 0, -1)
    if border:
        b = max(1, int(border * scale))
        m[:b], m[-b:], m[:, :b], m[:, -b:] = 0, 0, 0, 0
    return m


def ground_mask(frame: np.ndarray, scale: float = 0.5, close_px: int = 25) -> np.ndarray:
    """Mask uint8 (255 = mặt cỏ, gồm cả vạch trắng nằm trong cỏ) ở độ phân giải đã thu nhỏ.

    Dùng để chỉ lấy feature trên MẶT SÂN: khán đài/biển quảng cáo có độ sâu khác, camera không quay thuần
    nên homography ước lượng từ chúng làm sai lệch phối cảnh của mặt sân (SNGS-117: sai tới hàng chục mét)."""
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else frame
    h, s_, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    grass = ((h >= 30) & (h <= 90) & (s_ >= 40) & (v >= 40)).astype(np.uint8) * 255
    k = max(3, int(close_px * scale) | 1)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return grass


class CameraMotion:
    """method: 'orb' (mặc định), 'sift', 'lk' (optical flow Lucas-Kanade), 'ecc'."""

    def __init__(self, method: str = "orb", scale: float = 0.5, n_features: int = 3000,
                 ransac_px: float = 2.0, min_inliers: int = 40, ratio: float = 0.75):
        self.method, self.scale = method, scale
        self.ransac_px, self.min_inliers, self.ratio = ransac_px, min_inliers, ratio
        self.n_features = n_features
        if method == "orb":
            self._det = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
            self._norm = cv2.NORM_HAMMING
        elif method == "sift":
            self._det = cv2.SIFT_create(nfeatures=n_features)
            self._norm = cv2.NORM_L2
        elif method not in ("lk", "ecc"):
            raise ValueError(f"method không hỗ trợ: {method}")
        self._cache: dict = {}

    # ───── tiện ích ─────
    def prepare(self, frame: np.ndarray) -> np.ndarray:
        """BGR gốc -> ảnh xám đã thu nhỏ (lưu cái này thay cho frame gốc để tiết kiệm RAM)."""
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) \
            if self.scale != 1 else g

    def _to_full(self, M_small: np.ndarray) -> np.ndarray:
        S = np.diag([self.scale, self.scale, 1.0])
        M = np.linalg.inv(S) @ M_small @ S
        return M / M[2, 2]

    def _features(self, key, img, mask):
        if key is not None and key in self._cache:
            return self._cache[key]
        kp, des = self._det.detectAndCompute(img, mask)
        if key is not None:
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[key] = (kp, des)
        return kp, des

    # ───── API ─────
    def estimate(self, ref: np.ndarray, cur: np.ndarray, ref_mask=None, cur_mask=None,
                 ref_key=None, cur_key=None) -> MotionResult:
        """ref, cur: ảnh xám đã `prepare`. Trả M (cur -> ref, pixel ảnh gốc)."""
        if self.method in ("orb", "sift"):
            return self._feat(ref, cur, ref_mask, cur_mask, ref_key, cur_key)
        if self.method == "lk":
            return self._lk(ref, cur, ref_mask, cur_mask)
        return self._ecc(ref, cur, ref_mask)

    def _fit(self, p_cur, p_ref, n_matches) -> MotionResult:
        if len(p_cur) < max(8, self.min_inliers // 2):
            return MotionResult(None, 0, n_matches)
        M, inl = cv2.findHomography(p_cur, p_ref, cv2.RANSAC, self.ransac_px, maxIters=2000, confidence=0.995)
        n_in = int(inl.sum()) if inl is not None else 0
        if M is None or n_in < self.min_inliers:
            return MotionResult(None, n_in, n_matches)
        return MotionResult(self._to_full(M), n_in, n_matches)

    def _feat(self, ref, cur, ref_mask, cur_mask, ref_key, cur_key) -> MotionResult:
        kr, dr = self._features(ref_key, ref, ref_mask)
        kc, dc = self._features(cur_key, cur, cur_mask)
        if dr is None or dc is None or len(kr) < 8 or len(kc) < 8:
            return MotionResult(None, 0, 0)
        knn = cv2.BFMatcher(self._norm).knnMatch(dc, dr, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        p_cur = np.float32([kc[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        p_ref = np.float32([kr[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        return self._fit(p_cur, p_ref, len(good))

    def _lk(self, ref, cur, ref_mask, cur_mask) -> MotionResult:
        p_ref = cv2.goodFeaturesToTrack(ref, maxCorners=self.n_features, qualityLevel=0.01,
                                        minDistance=7, mask=ref_mask, blockSize=7)
        if p_ref is None or len(p_ref) < 8:
            return MotionResult(None, 0, 0)
        lk = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p_cur, st, _ = cv2.calcOpticalFlowPyrLK(ref, cur, p_ref, None, **lk)
        p_back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, ref, p_cur, None, **lk)
        fb = np.linalg.norm((p_back - p_ref).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if cur_mask is not None:
            pc = p_cur.reshape(-1, 2)
            inside = (pc[:, 0] >= 0) & (pc[:, 1] >= 0) & (pc[:, 0] < cur.shape[1]) & (pc[:, 1] < cur.shape[0])
            good &= inside
            idx = np.where(good)[0]
            good[idx] = cur_mask[pc[idx, 1].astype(int), pc[idx, 0].astype(int)] > 0
        return self._fit(p_cur[good], p_ref[good], int(good.sum()))

    def _ecc(self, ref, cur, ref_mask) -> MotionResult:
        warp = np.eye(3, dtype=np.float32)
        try:
            _, warp = cv2.findTransformECC(ref.astype(np.float32), cur.astype(np.float32), warp,
                                           cv2.MOTION_HOMOGRAPHY,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5),
                                           ref_mask, 5)
        except cv2.error:
            return MotionResult(None, 0, 0)
        # warp: pixel ref -> pixel cur  => M (cur -> ref) = warp^-1
        M = np.linalg.inv(warp.astype(np.float64))
        return MotionResult(self._to_full(M), self.min_inliers, self.min_inliers)


def detect_shot_cuts(video_path: str, thresh: float = 0.6, scale: float = 0.25) -> tuple[list[int], int, float]:
    """Phát hiện cắt cảnh bằng tương quan histogram HSV giữa 2 frame liên tiếp.

    Trả về (danh sách frame_id bắt đầu shot mới, tổng số frame, fps).
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    prev, cuts, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.resize(f, None, fx=scale, fy=scale)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL) < thresh:
            cuts.append(i)
        prev, i = hist, i + 1
    cap.release()
    return cuts, i, fps
