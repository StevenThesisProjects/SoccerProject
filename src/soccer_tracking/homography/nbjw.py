"""H tự động cho video thật: NBJW (No Bells Just Whistles, CVPR 2024) mỗi `every` frame + ghép với GMC.

Cùng thuật toán đã cho số báo cáo trên 49 video test (lúc đó NBJW chạy trên Kaggle với ảnh đã trích), chỉ khác là chạy
tại chỗ trên frame của video, lưới điểm theo kích thước video thật, và `fuse` chỉ giữ H của neo gần nhất tối đa `hold`
frame. Lệnh chạy (NBJW + GMC -> H_per_frame.npy): `python -m soccer_tracking.homography.auto` (xem auto.py).

1. `NBJW.calibrate(frame)`: ảnh thu về 960x540 -> 2 mạng HRNet (keypoint sân + vạch) -> keypoint -> hiệu chuẩn camera
   (FramebyFrameCalib.heuristic_voting) -> H ảnh -> sân. Bỏ frame có < `min_kp` keypoint, lỗi chiếu > `max_rep` px,
   hoặc H vô lý (`sane`).
2. `fuse`: với frame t, mỗi frame neo k (cùng shot, |k - t| <= W) cho ứng viên H_kp[k] · H_gmc[k]^-1 · H_gmc[t];
   lấy trung vị trên lưới điểm ảnh rồi khớp lại H (bỏ được neo NBJW sai).
   H_gmc chỉ cần chuyển động tương đối trong shot.

Cần mã NBJW (https://github.com/mguti97/No-Bells-Just-Whistles, giấy phép GPL-2.0) đúng commit `NBJW_COMMIT` và trọng số
SV_kp / SV_lines (nhóm dùng bản fine-tune SV_kp_ft / SV_lines_ft). Mã NBJW không nằm trong repo này; chỗ sửa duy nhất là
`patch_numpy2`. Cách cài: docs/reference/homography.md, mục 5.1.
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import cv2
import numpy as np

SN_OFFSET = np.array([52.5, 34.0])
S = np.array([[1, 0, SN_OFFSET[0]], [0, 1, SN_OFFSET[1]], [0, 0, 1.0]])   # SoccerNet (tâm sân) -> dự án (góc sân)
NBJW_COMMIT = "bd993b31c2917096c23bb8aadf148314d17f8345"     # 25/10/2024; patch_numpy2 sửa theo đúng bản này
KP_T, LN_T = 0.1486, 0.3880          # ngưỡng mặc định của inference.py trong NBJW
NET_W, NET_H = 960, 540              # kích thước ảnh đưa vào mạng (giống ảnh đã trích cho Kaggle)
CROSSBAR = (12, 15, 16, 19)          # điểm xà ngang (z = -2.44), không nằm trên mặt sân


def norm(H):
    H = H / abs(H[2, 2])
    return H if H[2, 1] >= 0 else -H


def grid(w: int, h: int) -> np.ndarray:
    """Lưới 9x6 điểm ảnh (nửa dưới khung hình) dùng để ghép H - như kp_fuse.GRID nhưng theo kích thước video."""
    sx, sy = w / 1920, h / 1080
    xs, ys = np.linspace(60 * sx, w - 60 * sx, 9), np.linspace(h * 0.35, h - 30 * sy, 6)
    return np.array([[x, y] for x in xs for y in ys])


def proj(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3], q[:, 2]


def sane(H, w: int, h: int, margin: float = 25.0) -> bool:
    """H hợp lệ: điểm nửa dưới ảnh nằm trước camera (w > 0) và trong sân nới rộng."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    g = grid(w, h)
    xy, z = proj(H, g[g[:, 1] > h * 0.6])
    return bool(np.all(z > 0) and np.all((xy[:, 0] > -margin) & (xy[:, 0] < 105 + margin)
                                          & (xy[:, 1] > -margin) & (xy[:, 1] < 68 + margin)))


def patch_numpy2(repo: Path) -> None:
    """numpy 2 không cho np.cross với vector 2 chiều -> thay bằng tích có hướng 2D (giống notebook Kaggle).

    Chạy lại vô hại."""
    p = Path(repo) / "utils" / "utils_keypoints.py"
    s = p.read_text(encoding="utf-8")
    s2 = re.sub(r"np\.cross\((v[wi]1), (v[wi]2)\)", r"(\1[..., 0] * \2[..., 1] - \1[..., 1] * \2[..., 0])", s)
    if s2 != s:
        p.write_text(s2, encoding="utf-8")


class NBJW:
    def __init__(self, repo, kp_weights, lines_weights, device: str = "cuda", min_kp: int = 6, max_rep: float = 15.0):
        import torch
        import yaml
        repo = Path(repo).resolve()
        if not (repo / "model" / "cls_hrnet.py").exists():
            raise FileNotFoundError(f"Không thấy mã NBJW ở {repo} (chạy setup_nbjw.ps1 hoặc sửa models.nbjw_repo)")
        for w in (kp_weights, lines_weights):
            if not Path(w).exists():
                raise FileNotFoundError(f"Thiếu trọng số NBJW {w} (xem HUONG_DAN.md, mục Model)")
        patch_numpy2(repo)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )
        self.torch, self.dev = torch, (device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self._calib_cls = FramebyFrameCalib
        self._kp_fn, self._ln_fn = get_keypoints_from_heatmap_batch_maxpool, get_keypoints_from_heatmap_batch_maxpool_l
        self._complete, self._to_dict = complete_keypoints, coords_to_dict
        self.min_kp, self.max_rep = min_kp, max_rep

        def load(fn, cfg, w):
            m = fn(yaml.safe_load((repo / "config" / cfg).read_text()))
            m.load_state_dict(torch.load(w, map_location=self.dev, weights_only=False))
            return m.to(self.dev).eval()
        self.model = load(get_cls_net, "hrnetv2_w48.yaml", kp_weights)
        self.model_l = load(get_cls_net_l, "hrnetv2_w48_l.yaml", lines_weights)

    def keypoints(self, frame_bgr: np.ndarray) -> dict:
        import torchvision.transforms.functional as TF
        im = cv2.resize(frame_bgr, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        x = TF.to_tensor(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).float().unsqueeze(0).to(self.dev)
        with self.torch.no_grad():
            hm = self.model(x)
            kd = self._to_dict(self._kp_fn(hm[:, :-1]), threshold=KP_T)
            hl = self.model_l(x)
            ld = self._to_dict(self._ln_fn(hl[:, :-1]), threshold=LN_T)
        return self._complete(kd, ld, w=NET_W, h=NET_H, normalize=True)[0]

    def calibrate(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, dict]:
        """-> (H ảnh -> sân theo toạ độ dự án (góc sân, mét) hoặc None, thông tin)."""
        h, w = frame_bgr.shape[:2]
        kp = self.keypoints(frame_bgr)
        n_kp = sum(1 for k in kp if k not in CROSSBAR)
        info = {"n_kp": n_kp, "rep_err": None, "ok": False}
        if n_kp < self.min_kp:
            return None, info
        try:
            cam = self._calib_cls(iwidth=w, iheight=h, denormalize=True)
            cam.update(copy.deepcopy(kp))
            r = cam.heuristic_voting()
        except Exception as e:                       # NBJW đôi khi lỗi số học ở frame xấu
            info["err"] = repr(e)[:200]
            return None, info
        if r is None:
            return None, info
        c = r["cam_params"]
        It = np.eye(4)[:-1]
        It[:, -1] = -np.array(c["position_meters"])
        pp = c["principal_point"]
        Q = np.array([[c["x_focal_length"], 0, pp[0]], [0, c["y_focal_length"], pp[1]], [0, 0, 1]])
        Hw2i = (Q @ (np.array(c["rotation_matrix"]) @ It))[:, [0, 1, 3]]
        Hi2w = np.linalg.inv(Hw2i)
        info["rep_err"] = float(r["rep_err"])
        if info["rep_err"] > self.max_rep:
            return None, info
        H = norm(S @ (Hi2w / Hi2w[2, 2]))
        if not sane(H, w, h):
            return None, info
        info["ok"] = True
        return H, info


def fuse(n: int, Hk: dict[int, np.ndarray], Hg: np.ndarray, shot: np.ndarray, w: int, h: int, W: int = 25,
         hold: int = 2, return_counts: bool = False):
    """Ghép H NBJW (dict frame -> H) với chuyển động GMC (Hg: ảnh t -> ảnh đầu shot). -> (H (n,3,3), nguồn từng frame).

    nguồn: 0 = không có, 1 = ghép trung vị, 2 = NBJW gần nhất (frame không có GMC), 3 = GMC từ neo xa hơn W.
    `hold`: khi không có GMC, H của neo gần nhất chỉ được giữ tối đa chừng này frame, xa hơn thì để NaN. Camera vẫn quay
    nên H giữ lâu sẽ lệch dần. Mặc định 2 = nửa khoảng cách giữa hai lần chạy NBJW (mỗi 5 frame).
    `return_counts=True`: trả thêm số neo NBJW đã dùng cho từng frame (0 nếu frame không có H)."""
    G = grid(w, h)
    out = np.full((n, 3, 3), np.nan)
    src, cnt = np.zeros(n, int), np.zeros(n, int)
    ks = np.array(sorted(Hk), int)
    gok = np.array([np.all(np.isfinite(Hg[t])) for t in range(n)])
    for t in range(n):
        if len(ks) == 0:
            break
        near = ks[(np.abs(ks - t) <= W) & (shot[ks] == shot[t])]
        cands = [Hk[k] @ np.linalg.inv(Hg[k]) @ Hg[t] for k in near if gok[t] and gok[k]]
        if cands:
            med = np.median(np.stack([proj(C, G)[0] for C in cands]), axis=0)
            ok = np.all(np.isfinite(med), axis=1)
            Hf, _ = cv2.findHomography(G[ok], med[ok], 0) if ok.sum() >= 4 else (None, None)
            if Hf is not None:
                out[t], src[t], cnt[t] = norm(Hf), 1, len(cands)
                continue
        same = ks[shot[ks] == shot[t]]
        if not len(same):
            continue
        k = same[np.argmin(np.abs(same - t))]
        if gok[t] and gok[k]:
            out[t], src[t], cnt[t] = norm(Hk[k] @ np.linalg.inv(Hg[k]) @ Hg[t]), 3, 1
        elif abs(k - t) <= hold:
            out[t], src[t], cnt[t] = Hk[k], 2, 1
    return (out, src, cnt) if return_counts else (out, src)
