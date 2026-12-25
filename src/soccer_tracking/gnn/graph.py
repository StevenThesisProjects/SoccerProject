"""Dữ liệu đồ thị cho GNN tracker (Task 3.9, 3.10).

Đồ thị theo cửa sổ K frame:
  * node  = detection
  * edge  = cặp detection ở 2 frame KHÁC nhau (cạnh có hướng quá khứ -> tương lai), cách nhau < K frame.
    Giới hạn: mỗi node j chỉ nối tới `k_neighbors` node gần nhất ở MỖI frame quá khứ, trong cổng vật lý
    (v ≤ v_max khi có toạ độ sân) -> giảm số cạnh từ O(N²) xuống O(N·K·k).
  * nhãn edge = 1 nếu 2 detection cùng ID ground-truth (ghép det↔GT bằng IoU ≥ 0.5, Hungarian mỗi frame).

Đặc trưng (feature flags để ablation, Task 3.11):
  node: [X, Y] (mét, chuẩn hoá) | [u, v] ảnh | [w, h] | conf | vận tốc prior từ pitch-KF | histogram màu áo
        | [ReID D chiều, khi use_reid]
  edge: Δt, ΔX, ΔY, d/gate, Δu, Δv, log tỉ lệ w/h, IoU, khoảng cách màu, lệch vận tốc so với KF, cùng đội
        | [khoảng cách cosine ReID, khi use_reid]
ReID vừa là đặc trưng node vừa là đặc trưng cạnh, như paper hockey (arXiv 2405.13397). Checkpoint cũ không có
`use_reid` -> mặc định False, số chiều không đổi.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from ..tracking.assoc import iou_matrix


@dataclass
class GraphConfig:
    window: int = 10
    k_neighbors: int = 3
    v_max: float = 10.0
    gate_margin: float = 3.0
    use_bev: bool = True
    use_app: bool = True
    use_vel: bool = True
    use_team: bool = False
    img_w: float = 1920.0
    img_h: float = 1080.0
    fps: float = 25.0
    app_dim: int = 48
    use_reid: bool = False
    reid_dim: int = 128

    def node_dim(self) -> int:
        return 2 + 2 + 2 + 1 + 1 + 3 + (self.app_dim if self.use_app else 0) + (self.reid_dim if self.use_reid else 0)

    def edge_dim(self) -> int:
        return 1 + 4 + 2 + 2 + 1 + 1 + 1 + 1 + (1 if self.use_reid else 0)


@dataclass
class NodeTable:
    """Dữ liệu thô của các node trong cửa sổ (numpy)."""
    frame: np.ndarray        # (N,) int
    bbox: np.ndarray         # (N,4)
    conf: np.ndarray         # (N,)
    xy: np.ndarray           # (N,2) NaN nếu không có H
    vel: np.ndarray          # (N,2) prior vận tốc (m/s), NaN nếu chưa biết
    app: np.ndarray | None   # (N,D)
    team: np.ndarray         # (N,) -1 chưa biết
    label: np.ndarray | None = None   # (N,) gt id, -1 = FP / chưa gán
    reid: np.ndarray | None = None    # (N,R) ReID chuẩn hoá L2, None = không có

    def __len__(self):
        return len(self.frame)

    @staticmethod
    def concat(tables: list[NodeTable]) -> NodeTable:
        def cat(name):
            arrs = [getattr(t, name) for t in tables]
            if any(a is None for a in arrs):
                return None
            return np.concatenate(arrs, axis=0)
        return NodeTable(*(cat(n) for n in ("frame", "bbox", "conf", "xy", "vel", "app", "team", "label", "reid")))


def iou_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU từng cặp hàng (a[k], b[k])."""
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def node_features(nt: NodeTable, cfg: GraphConfig) -> np.ndarray:
    b = nt.bbox
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    u, v = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
    has_xy = np.all(np.isfinite(nt.xy), axis=1) & cfg.use_bev
    xy = np.where(has_xy[:, None], nt.xy, 0.0)
    has_v = np.all(np.isfinite(nt.vel), axis=1) & cfg.use_vel & has_xy
    vel = np.where(has_v[:, None], nt.vel, 0.0)
    f = [xy[:, :1] / 52.5 - 1, xy[:, 1:2] / 34 - 1, u[:, None] / cfg.img_w, v[:, None] / cfg.img_h,
         w[:, None] / cfg.img_h * 10, h[:, None] / cfg.img_h * 10, nt.conf[:, None], has_xy[:, None].astype(float),
         vel / 10.0, has_v[:, None].astype(float)]
    if cfg.use_app:
        f.append(nt.app if nt.app is not None else np.full((len(nt), cfg.app_dim), 1.0 / cfg.app_dim))
    if cfg.use_reid:
        f.append(nt.reid if nt.reid is not None else np.zeros((len(nt), cfg.reid_dim)))
    return np.concatenate(f, axis=1).astype(np.float32)


def build_edges(nt: NodeTable, cfg: GraphConfig, only_dst_frame: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (edge_index (2,E) [src quá khứ, dst tương lai], edge_attr (E, edge_dim))."""
    frames = np.unique(nt.frame)
    by_f = {f: np.where(nt.frame == f)[0] for f in frames}
    b = nt.bbox
    hgt = np.maximum(b[:, 3] - b[:, 1], 1.0)
    wid = np.maximum(b[:, 2] - b[:, 0], 1.0)
    foot = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    has_xy = np.all(np.isfinite(nt.xy), axis=1) & cfg.use_bev
    src, dst = [], []
    dst_frames = [only_dst_frame] if only_dst_frame is not None else frames
    for fj in dst_frames:
        J = by_f.get(fj, np.array([], int))
        if len(J) == 0:
            continue
        for fi in frames:
            if fi >= fj or fj - fi >= cfg.window:
                continue
            Ip = by_f[fi]
            dt = (fj - fi) / cfg.fps
            # khoảng cách dùng để chọn hàng xóm: mét nếu có H, ngược lại pixel / chiều cao
            dpx = np.linalg.norm(foot[J][:, None, :] - foot[Ip][None, :, :], axis=2) / hgt[J][:, None]
            dm = np.linalg.norm(nt.xy[J][:, None, :] - nt.xy[Ip][None, :, :], axis=2)
            both = has_xy[J][:, None] & has_xy[Ip][None, :]
            gate = cfg.v_max * dt * 1.5 + cfg.gate_margin
            dist = np.where(both, dm / gate, dpx / (2.0 + 1.5 * (fj - fi)))
            dist[~np.isfinite(dist)] = np.inf
            for a, j in enumerate(J):
                order = np.argsort(dist[a])[: cfg.k_neighbors]
                for o in order:
                    if dist[a, o] <= 1.0:
                        src.append(Ip[o])
                        dst.append(j)
    if not src:
        return np.zeros((2, 0), np.int64), np.zeros((0, cfg.edge_dim()), np.float32)
    src, dst = np.array(src), np.array(dst)
    dtf = (nt.frame[dst] - nt.frame[src]).astype(float)
    dts = dtf / cfg.fps
    both = has_xy[src] & has_xy[dst]
    dxy = np.where(both[:, None], nt.xy[dst] - nt.xy[src], 0.0)
    dist = np.linalg.norm(dxy, axis=1)
    gate = cfg.v_max * dts + cfg.gate_margin
    duv = (foot[dst] - foot[src]) / hgt[src][:, None]
    iou = iou_pairs(b[src], b[dst])
    if cfg.use_app and nt.app is not None:
        app_d = 1.0 - np.minimum(nt.app[src], nt.app[dst]).sum(axis=1)
    else:
        app_d = np.zeros(len(src))
    has_v = both & np.all(np.isfinite(nt.vel[src]), axis=1) & cfg.use_vel
    vdev = np.where(has_v, np.linalg.norm(dxy / dts[:, None] - np.nan_to_num(nt.vel[src]), axis=1) / cfg.v_max, 0.0)
    same_team = np.zeros(len(src))
    if cfg.use_team:
        known = (nt.team[src] >= 0) & (nt.team[dst] >= 0)
        same_team = np.where(known, np.where(nt.team[src] == nt.team[dst], 1.0, -1.0), 0.0)
    attr = np.c_[dtf / 10.0, dxy / 10.0, np.minimum(dist / gate, 3.0), both.astype(float),
                 np.clip(duv, -10, 10), np.log(hgt[dst] / hgt[src]), np.log(wid[dst] / wid[src]), iou, app_d,
                 np.minimum(vdev, 3.0), same_team]
    if cfg.use_reid:
        # 1 − cosine (ReID đã chuẩn hoá L2); thiếu ReID -> 0.5 (trung tính)
        rd = 1.0 - (nt.reid[src] * nt.reid[dst]).sum(axis=1) if nt.reid is not None else np.full(len(src), 0.5)
        attr = np.c_[attr, rd]
    return np.stack([src, dst]).astype(np.int64), attr.astype(np.float32)


def edge_labels(nt: NodeTable, edge_index: np.ndarray) -> np.ndarray:
    s, d = edge_index
    return ((nt.label[s] == nt.label[d]) & (nt.label[s] > 0)).astype(np.float32)


def to_pyg(nt: NodeTable, cfg: GraphConfig, with_labels: bool = True, only_dst_frame: int | None = None):
    from torch_geometric.data import Data
    ei, ea = build_edges(nt, cfg, only_dst_frame)
    data = Data(x=torch.from_numpy(node_features(nt, cfg)), edge_index=torch.from_numpy(ei),
                edge_attr=torch.from_numpy(ea))
    if with_labels and nt.label is not None:
        data.y = torch.from_numpy(edge_labels(nt, ei))
    data.num_nodes = len(nt)
    return data


# ───────────────────────── từ sequence -> các NodeTable mỗi frame ─────────────────────────
def match_dets_to_gt(dets, gt_frame, iou_thr: float = 0.5) -> np.ndarray:
    """gt id cho từng detection (-1 nếu không khớp)."""
    lab = np.full(len(dets), -1, int)
    if len(dets) == 0 or len(gt_frame) == 0:
        return lab
    b = np.array([d.bbox for d in dets])
    g = gt_frame[["x1", "y1", "x2", "y2"]].to_numpy()
    iou = iou_matrix(b, g)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] >= iou_thr
    lab[r[ok]] = gt_frame["id"].to_numpy()[c[ok]]
    return lab


def velocity_priors(dets_by_frame: dict, H, n_frames: int, fps: float) -> dict[int, np.ndarray]:
    """Chạy pitch-KF cổ điển (cấu hình B + OCR) để lấy vận tốc KF gắn cho từng detection (motion prior).

    dets_by_frame phải là danh sách ĐÃ lọc class (không có bóng).
    """
    from ..tracking.pitch_tracker import PitchTracker
    trk = PitchTracker(fps, use_team=False, use_ocm=False, use_ocr=True, use_oru=True)
    out = {}
    for f in range(n_frames):
        dets = dets_by_frame.get(f, [])
        trk.update(f, dets, H[f] if H is not None else None)
        v = np.full((len(dets), 2), np.nan)
        for di, (_, vel) in getattr(trk, "match_log", {}).items():
            if np.linalg.norm(vel) > 0:
                v[di] = vel
        out[f] = v
    return out


def seq_node_tables(seq, cfg: GraphConfig, with_labels: bool = True, classes=("player", "goalkeeper", "referee")):
    """NodeTable cho từng frame của sequence (đã lọc class)."""
    from ..tracking.track_state import det_pitch_coords
    keeps = {f: [i for i, d in enumerate(seq.dets_by_frame.get(f, [])) if d.class_name in classes]
             for f in range(seq.n_frames)}
    filt = {f: [seq.dets_by_frame[f][i] for i in k] for f, k in keeps.items()}
    vel = velocity_priors(filt, seq.H, seq.n_frames, seq.fps) if cfg.use_vel and seq.H is not None else None
    out = {}
    for f in range(seq.n_frames):
        keep = keeps[f]
        D = filt[f]
        H = seq.H[f] if seq.H is not None else None
        xy, _ = det_pitch_coords(D, H)
        if xy is None:
            xy = np.full((len(D), 2), np.nan)
        v = vel[f] if vel is not None else np.full((len(D), 2), np.nan)
        app = seq.app_by_frame[f][keep] if seq.app_by_frame is not None else None
        reid = seq.reid_by_frame[f][keep] if cfg.use_reid and seq.reid_by_frame is not None else None
        team = np.array([seq.team_by_frame[f][i] for i in keep]) if seq.team_by_frame is not None \
            else np.full(len(D), -1)
        lab = None
        if with_labels and seq.gt is not None:
            lab = match_dets_to_gt(D, seq.gt[seq.gt.frame_id == f])
        out[f] = NodeTable(np.full(len(D), f), np.array([d.bbox for d in D], float).reshape(-1, 4),
                           np.array([d.conf for d in D], float), xy, v,
                           None if app is None else np.asarray(app, float).reshape(len(D), -1),
                           team.astype(int), lab,
                           None if reid is None else np.asarray(reid, float).reshape(len(D), -1))
    return out


def window_graphs(seq, cfg: GraphConfig, stride: int = 5):
    tables = seq_node_tables(seq, cfg)
    graphs = []
    for s in range(0, max(1, seq.n_frames - cfg.window + 1), stride):
        last = min(s + cfg.window, seq.n_frames) - 1
        nt = NodeTable.concat([tables[f] for f in range(s, last + 1)])
        # khi chạy online, detection của frame hiện tại CHƯA có vận tốc prior -> train cũng vậy
        nt.vel = nt.vel.copy()
        nt.vel[nt.frame == last] = np.nan
        if len(nt) < 2:
            continue
        g = to_pyg(nt, cfg)
        if g.edge_index.shape[1] > 0:
            graphs.append(g)
    return graphs


def config_dict(cfg: GraphConfig) -> dict:
    return asdict(cfg)
