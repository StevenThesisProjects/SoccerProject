"""TeamClassifier - phân đội theo màu áo, học KHÔNG giám sát trên từng clip (Task 4.2-4.3).

    clf = TeamClassifier(TeamConfig(feature="lab_mean")).fit(F, classes)   # F: (n, STATS_DIM); classes: class detector
    team = clf.predict_features(F2, classes2)     # (n,) int: 0/1 đội, 2 trọng tài, -1 không rõ
    team = clf.predict(crop_bgr)                  # 1 crop (cả người) -> team_id

Quy tắc theo class của detector (ball 0, goalkeeper 1, player 2, referee 3, other 4):
    player      gần tâm cụm nào thì thuộc đội đó; mơ hồ (margin nhỏ) hoặc ít pixel áo -> -1 (cờ "không xác định")
    referee     luôn 2 (dùng class của detector) - hoặc `ref_mode="cluster"`: cụm thứ 3 (xem dưới)
    goalkeeper  áo GK thường khác 2 đội; chỉ gán đội nếu đủ GẦN một tâm đội (trùng màu, trong bán kính phân tán),
                còn lại -1  (mode `gk="colour"`); `gk="unknown"` luôn -1
    ball/other  -1
Chế độ `extra_clusters=n`: K-means với k=2+n trên mọi người (kể cả GK/trọng tài); 2 cụm lớn nhất là hai đội,
cụm nhỏ còn lại là "màu lạ" (trọng tài/GK/nhân viên) -> -1 hoặc 2 nếu đa số thành viên là trọng tài.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from ..types import TEAM_REFEREE, TEAM_UNKNOWN
from . import features as ft
from .cluster import gmm, kmeans, pca_apply, pca_fit

CLS_BALL, CLS_GK, CLS_PLAYER, CLS_REF, CLS_OTHER = 0, 1, 2, 3, 4


def _transform_raw(F: np.ndarray, feature: str) -> np.ndarray:
    X = ft.select(F, feature).astype(np.float64)
    if feature.endswith("_hist"):
        X = np.sqrt(X)                    # Hellinger: khoảng cách Euclid trên sqrt(hist) = khoảng cách Hellinger
    return X


@dataclass
class TeamConfig:
    feature: str = "lab_mean"             # hsv_hist | hsv_mean | lab_mean | lab_hist
    method: str = "kmeans"                # kmeans | gmm
    region: str = "torso"                 # torso | third | torso_wide  (dùng khi predict từ crop)
    n_pca: int = 0                        # >0: PCA trước khi phân cụm (hữu ích cho histogram)
    min_pixels: int = 25                  # ít pixel áo hơn -> không xác định
    max_grass: float = 0.85               # tỉ lệ cỏ trong vùng cắt cao hơn -> không xác định
    margin: float = 0.10                  # (d2-d1)/(d1+d2) < margin -> không xác định
    gk: str = "colour"                    # colour | unknown
    gk_radius: float = 2.0                # GK gán đội nếu d <= gk_radius * (bán kính P90 của đội)
    ref_mode: str = "class"               # class | cluster
    extra_clusters: int = 0               # >0: phân cụm k = 2 + n
    trim: float = 0.0                     # bỏ tỉ lệ mẫu xa tâm nhất rồi fit lại (loại outlier GK/trọng tài lẫn vào)
    seed: int = 0


@dataclass
class TeamClassifier:
    cfg: TeamConfig = field(default_factory=TeamConfig)
    centers_: np.ndarray | None = None        # (2, d) tâm 2 đội trong không gian đã biến đổi, đã sắp xếp
    radius_: np.ndarray | None = None         # (2,) bán kính P90 mỗi đội
    extra_: np.ndarray | None = None          # (m, d) tâm các cụm lạ
    extra_is_ref_: np.ndarray | None = None
    pca_: tuple | None = None
    gmm_ = None
    fit_info_: dict = field(default_factory=dict)

    # ───────── nội bộ ─────────
    def _space(self, F: np.ndarray) -> np.ndarray:
        X = _transform_raw(F, self.cfg.feature)
        if self.pca_ is not None:
            X = pca_apply(X, *self.pca_)
        return X

    def _valid(self, F: np.ndarray) -> np.ndarray:
        meta = ft.select(F, "meta")
        return (meta[:, 0] >= self.cfg.min_pixels) & (meta[:, 1] <= self.cfg.max_grass)

    # ───────── huấn luyện ─────────
    def fit(self, F: np.ndarray, classes: np.ndarray | None = None) -> TeamClassifier:
        c = self.cfg
        F = np.asarray(F, np.float32)
        classes = np.full(len(F), CLS_PLAYER) if classes is None else np.asarray(classes)
        ok = self._valid(F)
        if c.extra_clusters > 0:
            use = ok & np.isin(classes, [CLS_PLAYER, CLS_GK, CLS_REF])
        else:
            use = ok & (classes == CLS_PLAYER)
        if use.sum() < 8:
            raise ValueError(f"quá ít mẫu để phân cụm ({int(use.sum())}); hạ min_pixels hoặc thêm frame")
        idx = np.flatnonzero(use)
        X = _transform_raw(F[idx], c.feature)
        self.pca_ = None
        if c.n_pca > 0 and X.shape[1] > c.n_pca:
            self.pca_ = pca_fit(X, c.n_pca)
            X = pca_apply(X, *self.pca_)
        k = 2 + c.extra_clusters
        if c.method == "gmm":
            g = gmm(X, k, seed=c.seed)
            C, lab = g.means, g.predict(X)
        else:
            C, lab, _ = kmeans(X, k, seed=c.seed)
        if c.trim > 0 and c.extra_clusters == 0:
            d = np.linalg.norm(X - C[lab], axis=1)
            keep = d <= np.quantile(d, 1 - c.trim)
            X, idx = X[keep], idx[keep]
            C, lab, _ = kmeans(X, k, seed=c.seed)
        sizes = np.bincount(lab, minlength=k)
        order_sz = np.argsort(-sizes)
        team_ids = order_sz[:2]
        L = ft.select(F[idx], "lab_mean")[:, 0]
        mean_l = np.array([L[lab == j].mean() if (lab == j).any() else 0 for j in team_ids])
        team_ids = team_ids[np.argsort(-mean_l)]        # đội 0 = áo sáng hơn (ổn định giữa các lần chạy)
        self.centers_ = C[team_ids]
        self.radius_ = np.array([np.quantile(np.linalg.norm(X[lab == j] - C[j], axis=1), 0.9)
                                 if (lab == j).sum() > 3 else 1.0 for j in team_ids]) + 1e-6
        rest = [j for j in range(k) if j not in team_ids]
        self.extra_ = C[rest] if rest else np.zeros((0, C.shape[1]))
        cls_u = classes[idx]
        self.extra_is_ref_ = np.array([(cls_u[lab == j] == CLS_REF).mean() > 0.5 if (lab == j).any() else False
                                       for j in rest], bool)
        self.fit_info_ = {"n_fit": int(len(idx)), "sizes": sizes.tolist(),
                          "separation": float(np.linalg.norm(self.centers_[0] - self.centers_[1])
                                              / (self.radius_.mean())),
                          "radius": self.radius_.round(4).tolist()}
        return self

    # ───────── dự đoán ─────────
    def distances(self, F: np.ndarray) -> np.ndarray:
        X = self._space(np.asarray(F, np.float32))
        return np.linalg.norm(X[:, None, :] - self.centers_[None], axis=2)

    def predict_features(self, F: np.ndarray, classes: np.ndarray | None = None,
                         return_conf: bool = False):
        c = self.cfg
        F = np.asarray(F, np.float32)
        n = len(F)
        classes = np.full(n, CLS_PLAYER) if classes is None else np.asarray(classes)
        out = np.full(n, TEAM_UNKNOWN, np.int8)
        conf = np.zeros(n, np.float32)
        if n == 0:
            return (out, conf) if return_conf else out
        D = self.distances(F)
        near = D.argmin(1)
        d1, d2 = D.min(1), D.max(1)
        marg = (d2 - d1) / (d1 + d2 + 1e-9)
        ok = self._valid(F)
        isp = (classes == CLS_PLAYER) & ok
        conf[:] = marg
        out[isp & (marg >= c.margin)] = near[isp & (marg >= c.margin)]
        # thủ môn: chỉ gán khi gần một tâm đội
        if c.gk == "colour":
            g = (classes == CLS_GK) & ok
            close = d1 <= c.gk_radius * self.radius_[near]
            out[g & close & (marg >= c.margin)] = near[g & close & (marg >= c.margin)]
        # trọng tài
        isr = classes == CLS_REF
        if c.ref_mode == "class":
            out[isr] = TEAM_REFEREE
        elif self.extra_ is not None and len(self.extra_):
            X = self._space(F)
            dE = np.linalg.norm(X[:, None, :] - self.extra_[None], axis=2)
            e = dE.argmin(1)
            use = ok & (dE.min(1) < d1) & np.isin(classes, [CLS_PLAYER, CLS_GK, CLS_REF])
            for j in range(len(self.extra_)):
                m = use & (e == j)
                out[m] = TEAM_REFEREE if self.extra_is_ref_[j] else TEAM_UNKNOWN
        return (out, conf) if return_conf else out

    def predict(self, crop_bgr: np.ndarray, cls: int = CLS_PLAYER) -> int:
        """1 crop (ảnh BGR chứa cả người, bbox = toàn ảnh) -> team_id."""
        h, w = crop_bgr.shape[:2]
        F = ft.crop_stats(crop_bgr, (0, 0, w, h), ft.REGIONS[self.cfg.region])[None]
        return int(self.predict_features(F, np.array([cls]))[0])

    # ───────── lưu/đọc ─────────
    def to_json(self) -> str:
        return json.dumps({"cfg": asdict(self.cfg), "centers": self.centers_.tolist(), "radius": self.radius_.tolist(),
                           "extra": self.extra_.tolist(), "extra_is_ref": self.extra_is_ref_.tolist(),
                           "pca": None if self.pca_ is None else [self.pca_[0].tolist(), self.pca_[1].tolist()],
                           "info": self.fit_info_})

    @classmethod
    def from_json(cls, s: str) -> TeamClassifier:
        d = json.loads(s)
        o = cls(TeamConfig(**d["cfg"]))
        o.centers_, o.radius_ = np.array(d["centers"]), np.array(d["radius"])
        o.extra_, o.extra_is_ref_ = np.array(d["extra"]), np.array(d["extra_is_ref"], bool)
        o.pca_ = None if d["pca"] is None else (np.array(d["pca"][0]), np.array(d["pca"][1]))
        o.fit_info_ = d["info"]
        return o
