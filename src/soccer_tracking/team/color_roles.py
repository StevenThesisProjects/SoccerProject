"""Chia đội + nhóm "khác" (trọng tài, thủ môn) theo MÀU ÁO cho video thật, không dựa vào class của detector.

Vì sao: trên clip của nhóm, detector (train trên SoccerNet) hay gọi cầu thủ áo đen là "referee" và trọng tài áo
xanh ngọc là "player"; bộ chia đội cũ (team.run.classify_detections) bỏ trống ~1/3 box áo đen. Màu Lab trung bình
của vùng thân (đã bỏ điểm cỏ) tách rất rõ: áo đen L thấp, áo đỏ a* cao, áo xanh ngọc a* âm, áo xanh chuối L + b* cao.

Thuật toán (mọi bước không cần nhãn):
1. `torso_lab`: vùng thân 15-50% chiều cao box, bỏ 20% mỗi bên ngang; bỏ điểm cỏ (H 35-85, S >= 60, V >= 50)
   -> [L, a, b] trung bình (thang OpenCV 0-255), tỉ lệ điểm tối, tỉ lệ điểm bão hoà.
2. `cluster_colors`: K-means k cụm (mặc định 6) trên box người tin cậy (conf >= fit_conf); gộp dần hai cụm có tâm
   gần nhau nhất (tâm có trọng số) đến khi còn `n_groups` nhóm màu (mặc định 4: 2 đội + trọng tài + thủ môn).
   Hai nhóm lớn nhất là hai đội (0, 1; đội 0 là đội áo tối hơn), các nhóm còn lại là "khác" (2).
3. Mỗi box gán theo tâm K-means gần nhất; box quá xa mọi tâm (> `outlier` lần khoảng cách phân vị 90 trong cụm)
   hoặc không đủ điểm áo -> -1 (không rõ: box mờ, khán giả, quảng cáo).
"""

from __future__ import annotations

import cv2
import numpy as np

DIM = 5


def torso_lab(img: np.ndarray, box) -> np.ndarray:
    """-> [L, a, b, tỉ lệ tối, tỉ lệ bão hoà]; toàn 0 nếu vùng áo quá nhỏ / toàn cỏ."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.2 * bw)), int(min(img.shape[1], x2 - 0.2 * bw))
    ya, yb = int(max(0, y1 + 0.15 * bh)), int(min(img.shape[0], y1 + 0.5 * bh))
    if xb - xa < 2 or yb - ya < 2:
        return np.zeros(DIM, np.float32)
    c = img[ya:yb, xa:xb]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    grass = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] >= 60) & (hsv[:, 2] >= 50) & (lab[:, 0] < 200)
    px = lab[~grass]
    if len(px) < 5:
        return np.zeros(DIM, np.float32)
    return np.array([*px.mean(0), (px[:, 0] < 70).mean(), (hsv[~grass][:, 1] > 120).mean()], np.float32)


def _merge_groups(C: np.ndarray, n: np.ndarray, n_groups: int) -> list[list[int]]:
    groups = [[i] for i in range(len(C))]
    cen = [C[i].astype(float) for i in range(len(C))]
    w = [float(n[i]) for i in range(len(C))]
    while len(groups) > n_groups:
        best, pair = np.inf, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = np.linalg.norm(cen[i] - cen[j])
                if d < best:
                    best, pair = d, (i, j)
        i, j = pair
        cen[i] = (cen[i] * w[i] + cen[j] * w[j]) / (w[i] + w[j])
        w[i] += w[j]
        groups[i] += groups[j]
        del groups[j], cen[j], w[j]
    return groups


def cluster_colors(F: np.ndarray, fit: np.ndarray, k: int = 6, n_groups: int = 4, outlier: float = 2.0,
                   seed: int = 0) -> tuple[np.ndarray, dict]:
    """F (N, DIM) đặc trưng `torso_lab`; fit: mask box để học. -> (nhãn int8: 0/1 đội, 2 khác, -1 không rõ; info)."""
    valid = F[:, 0] > 0
    X = F[:, :3].astype(np.float32)
    fit = fit & valid
    lab = np.full(len(F), -1, np.int8)
    if fit.sum() < k * 10:
        return lab, {"error": f"quá ít box để học màu ({int(fit.sum())})"}
    cv2.setRNGSeed(seed)
    _, L, C = cv2.kmeans(X[fit], k, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1), 5,
                         cv2.KMEANS_PP_CENTERS)
    L = L.ravel()
    size = np.bincount(L, minlength=k)
    dfit = np.linalg.norm(X[fit] - C[L], axis=1)
    rad = np.array([np.percentile(dfit[L == c], 90) if (L == c).any() else 0 for c in range(k)])
    groups = _merge_groups(C, size, n_groups)
    gsize = [int(size[g].sum()) for g in groups]
    order = np.argsort(gsize)[::-1]
    teams = order[:2]
    gL = [float((C[groups[g], 0] * size[groups[g]]).sum() / max(1, gsize[g])) for g in teams]
    teams = teams[np.argsort(gL)]                       # đội 0 = đội áo tối hơn
    c2lab = np.full(k, 2, np.int8)
    for t, g in enumerate(teams):
        c2lab[groups[g]] = t
    D = np.linalg.norm(X[valid][:, None] - C[None], axis=2)
    near = D.argmin(1)
    far = D[np.arange(len(near)), near] > outlier * np.maximum(rad[near], 8.0)
    v = c2lab[near]
    v[far] = -1
    lab[valid] = v
    info = {"k": k, "n_groups": n_groups, "n_fit": int(fit.sum()),
            "groups": [{"label": int(c2lab[groups[g][0]]), "share": round(gsize[g] / max(1, sum(gsize)), 3),
                        "lab_center": np.round((C[groups[g]] * size[groups[g], None]).sum(0) / max(1, gsize[g]),
                                               1).tolist()} for g in order],
            "share": {str(t): round(float((lab == t).mean()), 3) for t in (-1, 0, 1, 2)}}
    small = [g for g in info["groups"] if g["label"] in (0, 1) and g["share"] < 0.15]
    if small:
        info["warning"] = "một đội chiếm < 15% box: có thể chia màu sai (kiểm tra team_gallery.jpg)"
    return lab, info


def relabel_dets(dets_by_frame: dict, team_by_frame: dict | None) -> int:
    """Sửa class detector theo màu (tại chỗ): đội 0/1 -> player; khác -> referee (giữ goalkeeper nếu detector nói
    goalkeeper); không rõ -> giữ nguyên. Bóng không đổi. -> số box đổi class."""
    if team_by_frame is None:
        return 0
    cid = {"goalkeeper": 1, "player": 2, "referee": 3}
    n = 0
    for f, lst in dets_by_frame.items():
        tm = team_by_frame.get(f) if hasattr(team_by_frame, "get") else None
        if tm is None:
            continue
        for d, t in zip(lst, tm, strict=True):
            if d.class_name not in cid or t == -1:
                continue
            new = "player" if t in (0, 1) else ("goalkeeper" if d.class_name == "goalkeeper" else "referee")
            if new != d.class_name:
                d.class_name, d.class_id = new, cid[new]
                n += 1
    return n

