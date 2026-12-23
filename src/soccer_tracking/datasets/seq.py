"""Định dạng "sequence" chuẩn dùng cho tune tracker và dữ liệu GNN (Task 3.8, 3.9).

<seq_dir>/
  seqinfo.json              {name, fps, width, height, n_frames, source, license, split}
  detections_v2.parquet     detections (schema 2.0) + .meta.json
  gt.txt                    MOTChallenge: frame(1-based), id, x, y, w, h, 1, class, visibility   [nếu có GT]
  H_per_frame.npy           (N, 3, 3) image -> pitch                                              [tuỳ chọn]
  appearance.npy            (N_det, D) theo đúng thứ tự dòng của detections_v2                     [tuỳ chọn]
  det_team.npy              (N_det,) đội của detection (từ team classifier, hoặc thật trong mô phỏng) [tuỳ chọn]
  reid.npy                  (N_det, D) đặc trưng ReID chuẩn hoá L2 (reid/extract.py)                [tuỳ chọn]

Clip của nhóm: tạo bằng `make_seq_from_clip` từ outputs/<clip>/... + data/gt/<clip>/gt.txt (M4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import detections_to_df, load_detections, save_detections
from ..types import Detection


@dataclass
class Seq:
    name: str
    info: dict
    dets_by_frame: dict[int, list[Detection]]
    gt: pd.DataFrame | None                  # cột: frame_id(0-based), id, x1, y1, x2, y2, cls, vis
    H: np.ndarray | None
    app_by_frame: dict[int, np.ndarray] | None
    team_by_frame: dict[int, list[int]] | None
    reid_by_frame: dict[int, np.ndarray] | None = None

    @property
    def n_frames(self) -> int:
        return int(self.info["n_frames"])

    @property
    def fps(self) -> float:
        return float(self.info.get("fps", 25.0))


def read_mot_gt(path) -> pd.DataFrame:
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    df = pd.DataFrame({"frame_id": a[:, 0].astype(int) - 1, "id": a[:, 1].astype(int),
                       "x1": a[:, 2], "y1": a[:, 3], "x2": a[:, 2] + a[:, 4], "y2": a[:, 3] + a[:, 5]})
    df["cls"] = a[:, 7].astype(int) if a.shape[1] > 7 else 1
    df["vis"] = a[:, 8] if a.shape[1] > 8 else 1.0
    return df


def write_mot_gt(df: pd.DataFrame, path) -> Path:
    out = np.c_[df.frame_id + 1, df.id, df.x1, df.y1, df.x2 - df.x1, df.y2 - df.y1,
                np.ones(len(df)), df.get("cls", pd.Series(np.ones(len(df)))).to_numpy(),
                df.get("vis", pd.Series(np.ones(len(df)))).to_numpy()]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, out, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.3f"], delimiter=",")
    return Path(path)


def _rows_order(dets_by_frame):
    """Danh sách (frame, idx trong frame) theo đúng thứ tự dòng mà detections_to_df ghi ra."""
    return [(f, i) for f in sorted(dets_by_frame) for i, _ in enumerate(dets_by_frame[f])]


def write_seq(seq_dir, name: str, dets_by_frame, info: dict, gt: pd.DataFrame | None = None, H=None,
              app_by_frame=None, team_by_frame=None) -> Path:
    d = Path(seq_dir)
    d.mkdir(parents=True, exist_ok=True)
    # det_id phải khớp vị trí trong list để thứ tự dòng ổn định
    for lst in dets_by_frame.values():
        for k, det in enumerate(lst):
            det.det_id = k
    save_detections(dets_by_frame, d / "detections_v2.parquet", {"n_frames": info["n_frames"], "source": name})
    order = _rows_order(dets_by_frame)
    if app_by_frame is not None:
        D = next((a.shape[1] for a in app_by_frame.values() if len(a)), 0)
        np.save(d / "appearance.npy", np.array([app_by_frame[f][i] for f, i in order], np.float32).reshape(-1, D))
    if team_by_frame is not None:
        np.save(d / "det_team.npy", np.array([team_by_frame[f][i] for f, i in order], np.int8))
    if H is not None:
        np.save(d / "H_per_frame.npy", np.asarray(H, float))
    if gt is not None:
        write_mot_gt(gt, d / "gt.txt")
    (d / "seqinfo.json").write_text(json.dumps({"name": name, **info}, indent=2, ensure_ascii=False), encoding="utf-8")
    return d


def load_seq(seq_dir) -> Seq:
    d = Path(seq_dir)
    info = json.loads((d / "seqinfo.json").read_text(encoding="utf-8"))
    dets, meta = load_detections(d / "detections_v2.parquet")
    n = int(info.get("n_frames", meta.get("n_frames", len(dets))))
    for f in range(n):
        dets.setdefault(f, [])
    order = _rows_order(dets)
    app = team = None
    if (d / "appearance.npy").exists():
        app = _per_frame(np.load(d / "appearance.npy"), dets, order)
    reid = _per_frame(np.load(d / "reid.npy"), dets, order) if (d / "reid.npy").exists() else None
    if (d / "det_team.npy").exists():
        T = np.load(d / "det_team.npy")
        team = {f: [-1] * len(v) for f, v in dets.items()}
        for row, (f, i) in enumerate(order):
            team[f][i] = int(T[row])
    H = np.load(d / "H_per_frame.npy") if (d / "H_per_frame.npy").exists() else None
    gt = read_mot_gt(d / "gt.txt") if (d / "gt.txt").exists() else None
    return Seq(info.get("name", d.name), info, dets, gt, H, app, team, reid)


def _per_frame(A: np.ndarray, dets, order) -> dict[int, np.ndarray]:
    """Mảng (N_det, D) theo thứ tự dòng detections_v2 -> {frame: (n_det_frame, D)} float32."""
    out = {f: np.zeros((len(v), A.shape[1]), np.float32) for f, v in dets.items()}
    for row, (f, i) in enumerate(order):
        out[f][i] = A[row]
    return out


def sim_to_seq(sim, seq_dir, name: str, split: str = "train") -> Path:
    """SimSequence -> thư mục seq (gt chỉ gồm người có visibility > 0)."""
    g = sim.gt
    gt = pd.DataFrame({"frame_id": g[:, 0].astype(int), "id": g[:, 1].astype(int), "x1": g[:, 2], "y1": g[:, 3],
                       "x2": g[:, 4], "y2": g[:, 5], "cls": np.ones(len(g), int), "vis": g[:, 8]})
    info = {"fps": sim.cfg.fps, "width": sim.cfg.size[0], "height": sim.cfg.size[1], "n_frames": sim.cfg.n_frames,
            "source": "synthetic (soccer_tracking.sim)", "license": "generated", "split": split,
            "seed": sim.cfg.seed}
    d = write_seq(seq_dir, name, sim.dets_by_frame, info, gt, sim.H_per_frame, sim.appearance, sim.det_team)
    # nhãn id thật của detection (chỉ mô phỏng mới có) - để kiểm tra matcher det↔GT
    order = _rows_order(sim.dets_by_frame)
    np.save(Path(d) / "det_gt_id.npy", np.array([sim.det_gt_id[f][i] for f, i in order], np.int32))
    return d


def detections_df(seq: Seq) -> pd.DataFrame:
    return detections_to_df(seq.dets_by_frame)


def seq_dirs(roots) -> list[Path]:
    """Danh sách thư mục sequence từ các đường dẫn (thư mục seq hoặc thư mục chứa nhiều seq)."""
    out = []
    for r in roots:
        r = Path(r)
        out += [r] if (r / "seqinfo.json").exists() else sorted(p for p in r.iterdir() if (p / "seqinfo.json").exists())
    return out
