"""Đo độ chính xác HEATMAP (đầu ra cuối của dự án) trên SoccerNet-GSR, so với heatmap dựng từ nhãn.

python scripts/heatmap_accuracy.py --data data/SoccerNetGS --split test --runs outputs/soccernet_test/kp_test \
    --trackers D_pitch_team_oc gnn_real --out outputs/soccernet_test/kp_test/results/heatmap_test.csv

Heatmap giống analytics/heatmap.py: lưới 0.5 m, Gaussian σ = 2 m. So sánh bằng độ trùng histogram (histogram
intersection) của hai mật độ chuẩn hoá tổng = 1: 1.0 = giống hệt, 0 = không chồng nhau.
  all_sim      heatmap mọi người trên sân (không cần ID) -> chỉ phụ thuộc toạ độ sân (H)
  union_sim    heatmap từng cầu thủ nếu GHÉP ĐÚNG mọi ID của họ (ID hoàn hảo) -> giới hạn do H
  best_sim     heatmap từng cầu thủ = heatmap của MỘT track ID khớp nhiều nhất (cách pipeline đang vẽ) -> H + ID
  coverage     % thời gian có mặt của cầu thủ mà track ID đó phủ được; purity: % điểm của track ID đó thuộc đúng cầu thủ
Khớp dự đoán ↔ nhãn theo từng frame bằng IoU bbox (Hungarian, IoU ≥ 0.5) -> dùng được cho cả bbox nhãn lẫn YOLO.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

CELL, SIGMA, PITCH, OFF = 0.5, 2.0, (105.0, 68.0), np.array([52.5, 34.0])


def dens(xy):
    nx, ny = int(PITCH[0] / CELL), int(PITCH[1] / CELL)
    xy = np.asarray(xy, float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(1)]
    xy = np.clip(xy, [0, 0], [PITCH[0] - 1e-6, PITCH[1] - 1e-6])
    H, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[ny, nx], range=[[0, PITCH[1]], [0, PITCH[0]]])
    H = cv2.GaussianBlur(H, (0, 0), SIGMA / CELL, borderType=cv2.BORDER_CONSTANT)
    s = H.sum()
    return H / s if s > 0 else H


def sim(a, b):
    return float(np.minimum(a, b).sum())


def load_gt(seq):
    d = json.loads((seq / "Labels-GameState.json").read_text())
    fidx = {im["image_id"]: i for i, im in enumerate(sorted(d["images"], key=lambda x: x["file_name"]))}
    rows = []
    for a in d["annotations"]:
        bp, bi = a.get("bbox_pitch"), a.get("bbox_image")
        if not bp or not bi or a["image_id"] not in fidx or a.get("category_id") not in (1, 2, 3):
            continue
        rows.append((fidx[a["image_id"]], a["track_id"], bi["x"], bi["y"], bi["x"] + bi["w"], bi["y"] + bi["h"],
                     bp["x_bottom_middle"] + OFF[0], bp["y_bottom_middle"] + OFF[1], a["attributes"].get("role")))
    return pd.DataFrame(rows, columns=["f", "gid", "x1", "y1", "x2", "y2", "X", "Y", "role"])


def iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def match(gt, tr, thr=0.5):
    """track_id khớp với mỗi dòng GT (NaN nếu không khớp), theo IoU từng frame."""
    tid = np.full(len(gt), np.nan)
    by_f = {f: g for f, g in tr.groupby("frame_id")}
    cols = ["x1", "y1", "x2", "y2"]
    for f, g in gt.groupby("f"):
        t = by_f.get(f)
        if t is None:
            continue
        M = iou(g[cols].to_numpy(float), t[cols].to_numpy(float))
        r, c = linear_sum_assignment(-M)
        ok = M[r, c] >= thr
        tid[gt.index.get_indexer(g.index[r[ok]])] = t.track_id.to_numpy()[c[ok]]
    return tid


def eval_seq(gt, tr, min_frames=50):
    tr = tr[tr.is_predicted == 0].copy()
    m = gt.reset_index(drop=True)
    m["track_id"] = match(m, tr)
    m["frame_id"] = m.f
    out = {"all_sim": sim(dens(gt[["X", "Y"]].values), dens(tr[["X_m", "Y_m"]].values))}
    tr_xy = {k: g[["X_m", "Y_m"]].values for k, g in tr.groupby("track_id")}
    per = []
    for _, g in m[m.role.isin(["player", "goalkeeper"])].groupby("gid"):
        if len(g) < min_frames:
            continue
        dg = dens(g[["X", "Y"]].values)
        hit = g.dropna(subset=["track_id"]).astype({"track_id": int})
        if hit.empty:
            per.append((0, 0, 0, 0))
            continue
        # union: vị trí dự đoán ở đúng các frame của cầu thủ (mọi ID của họ) -> chỉ còn lỗi H
        u = hit.merge(tr[["frame_id", "track_id", "X_m", "Y_m"]], on=["frame_id", "track_id"])
        best, n = Counter(hit.track_id).most_common(1)[0]
        per.append((sim(dg, dens(u[["X_m", "Y_m"]].values)), sim(dg, dens(tr_xy[best])),
                    n / len(g), n / len(tr_xy[best])))
    p = np.array(per).reshape(-1, 4)
    out.update(n_players=len(p), union_sim=p[:, 0].mean(), best_sim=p[:, 1].mean(), coverage=p[:, 2].mean(),
               purity=p[:, 3].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--trackers", nargs="+", default=["D_pitch_team_oc", "gnn_real"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for seq in sorted((a.data / a.split).glob("SNGS-*")):
        gt = None
        for run in a.runs:
            for t in a.trackers:
                p = run / "tracks" / t / seq.name / "tracks.csv"
                if not p.exists():
                    continue
                gt = load_gt(seq) if gt is None else gt
                rows.append({"run": run.name, "tracker": t, "seq": seq.name, **eval_seq(gt, pd.read_csv(p))})
        print(seq.name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["run", "tracker"])[["all_sim", "union_sim", "best_sim", "coverage", "purity"]].mean().round(3))


if __name__ == "__main__":
    main()
