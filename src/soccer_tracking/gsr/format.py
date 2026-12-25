"""Đọc/ghi định dạng SoccerNet-GSR (Labels-GameState.json, predictions JSON) và đổi hệ toạ độ.

Cấu trúc dataset (tải bằng `pip install SoccerNet`, xem docs/reference/soccernet_gsr.md):

    SoccerNetGS/<split>/SNGS-xxx/Labels-GameState.json
    SoccerNetGS/<split>/SNGS-xxx/img1/000001.jpg ...

Annotation "object" (người / bóng):
    image_id, track_id, attributes{role, team, jersey},
    bbox_image{x, y, x_center, y_center, w, h}   (pixel)
    bbox_pitch{x_bottom_left, y_bottom_left, x_bottom_middle, y_bottom_middle, x_bottom_right, y_bottom_right} (mét,
               gốc TÂM sân) = 3 điểm cạnh đáy bbox chiếu xuống sân bằng camera đã gán nhãn.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..homography.geometry import normalize_h
from ..types import Detection

SN_OFFSET = np.array([52.5, 34.0])          # tâm sân SoccerNet -> góc trên-trái (quy ước dự án)
SPLITS = ["train", "valid", "test", "challenge"]
# class của detector nhóm (model.names của best.pt) + "other" (nhân viên, cầu thủ dự bị... có trong GT SoccerNet)
ROLE_TO_CLASS = {"ball": 0, "goalkeeper": 1, "player": 2, "referee": 3, "other": 4}
ROLE_TO_CATEGORY = {"player": 1, "goalkeeper": 2, "referee": 3, "ball": 4, "other": 5}
PITCH_KEYS = ["x_bottom_left", "y_bottom_left", "x_bottom_middle", "y_bottom_middle",
              "x_bottom_right", "y_bottom_right"]


def sn_to_ours(xy) -> np.ndarray:
    return np.asarray(xy, float) + SN_OFFSET


def ours_to_sn(xy) -> np.ndarray:
    return np.asarray(xy, float) - SN_OFFSET


# ───────────────────────── đọc GT ─────────────────────────
def load_labels(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def frame_images(data: dict) -> list[dict]:
    """Danh sách image theo đúng thứ tự frame (frame_id 0-based = vị trí trong list)."""
    imgs = data["images"]
    key = (lambda im: im["file_name"]) if all("file_name" in im for im in imgs) else (lambda im: int(im["image_id"]))
    return sorted(imgs, key=key)


def image_paths(seq_dir: Path, images: list[dict], data: dict) -> list[Path]:
    """Đường dẫn ảnh theo thứ tự frame."""
    im_dir = Path(seq_dir) / data.get("info", {}).get("im_dir", "img1")
    return [im_dir / im.get("file_name", f"{i + 1:06d}.jpg") for i, im in enumerate(images)]


def is_labeled(im: dict) -> bool:
    return bool(im.get("has_labeled_person", True) and im.get("has_labeled_pitch", True)
                and im.get("has_labeled_camera", True))


def _bbox_xyxy(b: dict) -> tuple[float, float, float, float]:
    w, h = float(b["w"]), float(b["h"])
    if "x_center" in b and b["x_center"] is not None:
        x1, y1 = float(b["x_center"]) - w / 2, float(b["y_center"]) - h / 2
    else:
        x1, y1 = float(b["x"]), float(b["y"])
    return x1, y1, x1 + w, y1 + h


def objects_df(data: dict, key: str = "annotations") -> pd.DataFrame:
    """Annotation 'object' -> DataFrame: frame_id, image_id, track_id, role, team, jersey, x1..y2, 6 cột pitch (SN)."""
    fid = {im["image_id"]: i for i, im in enumerate(frame_images(data))}
    rows = []
    for a in data.get(key, []):
        if a.get("supercategory") != "object" or a["image_id"] not in fid:
            continue
        at = a.get("attributes") or {}
        x1, y1, x2, y2 = _bbox_xyxy(a["bbox_image"])
        bp = a.get("bbox_pitch") or {}
        rows.append({"frame_id": fid[a["image_id"]], "image_id": a["image_id"], "track_id": int(a["track_id"]),
                     "role": at.get("role"), "team": at.get("team"), "jersey": at.get("jersey"),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     **{k: (np.nan if bp.get(k) is None else float(bp[k])) for k in PITCH_KEYS}})
    cols = ["frame_id", "image_id", "track_id", "role", "team", "jersey", "x1", "y1", "x2", "y2", *PITCH_KEYS]
    return pd.DataFrame(rows, columns=cols)


# ───────────────────────── H từ nhãn ─────────────────────────
def correspondences(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """3 điểm cạnh đáy bbox (ảnh) ↔ 3 điểm bbox_pitch (đổi sang toạ độ dự án). Bỏ bóng."""
    g = g[(g.role != "ball") & g[PITCH_KEYS].notna().all(axis=1)]
    if len(g) == 0:
        return np.empty((0, 2)), np.empty((0, 2))
    xm = (g.x1 + g.x2) / 2
    img = np.concatenate([np.c_[g.x1, g.y2], np.c_[xm, g.y2], np.c_[g.x2, g.y2]])
    pit = np.concatenate([np.c_[g.x_bottom_left, g.y_bottom_left], np.c_[g.x_bottom_middle, g.y_bottom_middle],
                          np.c_[g.x_bottom_right, g.y_bottom_right]])
    return img.astype(float), sn_to_ours(pit)


def fit_h(img: np.ndarray, pit: np.ndarray, ransac_m: float = 0.5, min_people: int = 3):
    """H ảnh -> sân (mét, toạ độ dự án) từ các điểm GT của 1 frame. Trả (H | None, thống kê)."""
    n = len(img) // 3
    if n < min_people:
        return None, {"n_people": n, "ok": False}
    H, inl = cv2.findHomography(img, pit, cv2.RANSAC, ransac_m)
    if H is None or not np.all(np.isfinite(H)):
        return None, {"n_people": n, "ok": False}
    H = normalize_h(H)
    err = homography_errors(H, img, pit)
    return H, {"n_people": n, "ok": True, "inlier_ratio": float(inl.mean()), "median_m": float(np.median(err)),
               "p95_m": float(np.percentile(err, 95))}


def homography_errors(H: np.ndarray, img: np.ndarray, pit: np.ndarray) -> np.ndarray:
    p = np.c_[img, np.ones(len(img))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = p[:, :2] / p[:, 2:3]
    e = np.linalg.norm(xy - pit, axis=1)
    return np.where(p[:, 2] > 0, e, np.inf)


# ───────────────────────── GT -> input của tracker ─────────────────────────
def gt_detections(obj: pd.DataFrame, n_frames: int, size: tuple[int, int],
                  teams_out: dict | None = None) -> dict[int, list[Detection]]:
    """Detection 'oracle' = bbox GT (bỏ bóng), conf = 1 -> chỉ đánh giá phần TRACKING.

    `teams_out` (dict rỗng, tuỳ chọn): được điền {frame: [đội thật 0/1, trọng tài 2, -1]} cùng thứ tự detection
    (dùng làm 'oracle' cho team classifier)."""
    W, H = size
    if teams_out is not None:
        teams_out.update({f: [] for f in range(n_frames)})
    out: dict[int, list[Detection]] = {f: [] for f in range(n_frames)}
    for r in obj[obj.role != "ball"].itertuples(index=False):
        x1, y1, x2, y2 = max(0.0, r.x1), max(0.0, r.y1), min(float(W), r.x2), min(float(H), r.y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        role = r.role if r.role in ROLE_TO_CLASS else "other"
        lst = out[int(r.frame_id)]
        lst.append(Detection(int(r.frame_id), (x1, y1, x2, y2), 1.0, ROLE_TO_CLASS[role], role, len(lst)))
        if teams_out is not None:
            teams_out[int(r.frame_id)].append(2 if role == "referee" else {"left": 0, "right": 1}.get(r.team, -1))
    return out


def gt_mot(obj: pd.DataFrame, labeled_frames: set[int]) -> pd.DataFrame:
    g = obj[(obj.role != "ball") & obj.frame_id.isin(labeled_frames)]
    return pd.DataFrame({"frame_id": g.frame_id.astype(int), "id": g.track_id.astype(int), "x1": g.x1, "y1": g.y1,
                         "x2": g.x2, "y2": g.y2, "cls": 1, "vis": 1.0})


# ───────────────────────── predictions JSON ─────────────────────────
def _project(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    p = np.c_[uv, np.ones(len(uv))] @ H.T
    out = np.full((len(uv), 2), np.nan)
    ok = p[:, 2] > 1e-9
    out[ok] = p[ok, :2] / p[ok, 2:3]
    return out


def tracks_to_predictions(df: pd.DataFrame, H: np.ndarray | None, image_ids: list[str], video_id: str,
                          class_names: dict[int, str]) -> list[dict]:
    """tracks.csv -> list prediction theo định dạng nộp bài SoccerNet-GSR.

    bbox_pitch: điểm giữa = (X_m, Y_m) của tracker (đã lọc KF nếu là pitch tracker), hai góc = chiếu bằng H_t.
    Không có H ở frame đó -> bbox_pitch = None (bị bỏ khi chấm trên mặt sân, vẫn dùng được khi chấm trên ảnh).
    team/jersey = None: dự án chưa nhận diện đội trái/phải và số áo (GS-HOTA chính thức sẽ thấp - xem docs).
    """
    preds = []
    if len(df) == 0:
        return preds
    d = df.sort_values(["frame_id", "track_id"]).reset_index(drop=True)
    left = np.full((len(d), 2), np.nan)
    right = np.full((len(d), 2), np.nan)
    mid = d[["X_m", "Y_m"]].to_numpy(float, copy=True)   # bản ghi được (pandas CoW trả view chỉ đọc)
    if H is not None:
        for f, idx in d.groupby("frame_id").indices.items():
            Hf = H[f] if f < len(H) else None
            if Hf is None or not np.all(np.isfinite(Hf)):
                mid[idx] = np.nan
                continue
            g = d.iloc[idx]
            left[idx] = _project(Hf, np.c_[g.x1, g.y2])
            right[idx] = _project(Hf, np.c_[g.x2, g.y2])
            bad = ~np.all(np.isfinite(mid[idx]), axis=1)
            if bad.any():
                mid[idx[bad]] = _project(Hf, np.c_[(g.x1 + g.x2) / 2, g.y2])[bad]
    else:
        mid[:] = np.nan
    has = np.all(np.isfinite(left), 1) & np.all(np.isfinite(right), 1) & np.all(np.isfinite(mid), 1)
    L, M, R = ours_to_sn(left), ours_to_sn(mid), ours_to_sn(right)
    for i, r in enumerate(d.itertuples(index=False)):
        f = int(r.frame_id)
        if f >= len(image_ids):
            continue
        role = class_names.get(int(r.class_id), "player")
        role = role if role in ("player", "goalkeeper", "referee", "other") else "player"
        bp = None
        if has[i]:
            bp = dict(zip(PITCH_KEYS, map(float, (L[i, 0], L[i, 1], M[i, 0], M[i, 1], R[i, 0], R[i, 1])), strict=True))
        preds.append({
            "id": str(i), "image_id": str(image_ids[f]), "video_id": str(video_id), "track_id": int(r.track_id),
            "supercategory": "object", "category_id": ROLE_TO_CATEGORY[role],
            "attributes": {"role": role, "jersey": None, "team": None},
            "bbox_image": {"x": float(r.x1), "y": float(r.y1), "w": float(r.x2 - r.x1), "h": float(r.y2 - r.y1)},
            "bbox_pitch": bp, "confidence": float(r.conf),
        })
    return preds


def write_predictions(preds: list[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"predictions": preds}), encoding="utf-8")
    return path
