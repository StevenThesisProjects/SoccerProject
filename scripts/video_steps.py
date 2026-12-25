"""Chạy pipeline video THEO TỪNG BƯỚC, mỗi bước xuất 1 video + dữ liệu trung gian vào thư mục riêng -> xem lỗi từ bước nào.

    python scripts/video_steps.py --config ../videos/config.yaml --video ../videos/input/clip01.mp4
    python scripts/video_steps.py ... --rescan           # quét lại YOLO/ReID/NBJW (cần GPU) dù đã có kết quả quét
    python scripts/video_steps.py ... --render 1,2,5     # chỉ xuất video của các bước này (dữ liệu vẫn tính đủ)
    python scripts/video_steps.py ... --seconds 30       # chỉ xuất video 30 s đầu (tính toán vẫn trên cả clip)

Kết quả: <output_dir>_steps/<clip>/  (không đụng vào output/<clip>/ của pipeline chính)
    00_scan/          dữ liệu quét (copy từ output/<clip>/seq nếu cấu hình scan không đổi, ngược lại quét lại)
    01_detect/        YOLO thô: mọi box, màu theo class, nhãn class + conf
    02_homography/    vạch sân chiếu ngược theo H (màu theo nguồn H) + minimap ảnh chiếu xuống sân + chân cầu thủ
    03_team/          nhóm màu áo từng box (A / B / khác / không rõ) + class sau khi sửa theo màu
    04_filter/        box bị bỏ trước tracker: trùng (DUP) / ngoài sân (OUT)
    05_track_raw/     ID ngay sau tracker
    06_team_split/    track bị cắt vì đổi màu áo (ID mới đánh dấu *)
    07_merge/         sau nối ReID: "ID mới <- ID cũ"
    08_interp/        sau nội suy: box nội suy vẽ mảnh, nhãn "i"
    09_roles/         vai trò cuối từng track (cầu thủ / GK / trọng tài / ma) + track bị loại khỏi heatmap (xám)
    10_heatmap/       heatmap (như pipeline chính) + video frame | minimap vị trí cầu thủ
    README.md         số liệu từng bước + cách đọc

Logic bước 4-8 chép từ run_track() trong video_heatmap.py (cùng tham số), chỉ thêm phần lưu kết quả giữa chừng.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_heatmap as vh  # noqa: E402  (cũng vá cv2.imwrite/imread cho đường dẫn tiếng Việt)

ROOT = vh.ROOT
CLASS_COL = {"player": (40, 200, 40), "goalkeeper": (0, 165, 255), "referee": (255, 0, 255), "ball": (255, 255, 255)}
TEAM_COL = {0: (60, 60, 230), 1: (230, 160, 40), 2: (0, 230, 230), -1: (200, 200, 200)}
TEAM_NAME = {0: "A", 1: "B", 2: "khac", -1: "?"}
H_SRC = {0: ("khong co H", (0, 0, 255)), 1: ("ghep trung vi", (0, 220, 0)), 2: ("NBJW gan nhat", (0, 220, 220)),
         3: ("GMC tu neo xa", (0, 140, 255))}
ROLE_TAG = {"player": "", "goalkeeper": " GK", "referee": " R", "ghost": " ma"}


def id_color(tid: int) -> tuple:
    h = (int(tid) * 47) % 180
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def label(img, text, x, y, col, scale=0.7):
    x, y = int(x), int(max(12, y))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3 + (scale >= 0.7), cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1 + (scale >= 0.7), cv2.LINE_AA)


def box(img, b, col, th=2):
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, th)


# ───────────────────────── xuất video ─────────────────────────
class Renderer:
    """Mỗi bước 1 lần đọc video (cùng lấy mẫu / thu nhỏ như bước scan), vẽ, thu nhỏ theo --scale, ghi mp4."""

    def __init__(self, video: Path, cfg: dict, n: int, fps: float, root: Path, scale: float, seconds: float | None,
                 render: set | None):
        self.video, self.cfg, self.n, self.fps, self.root = video, cfg, n, fps, root
        self.scale, self.render = scale, render
        self.last = n - 1 if not seconds else min(n - 1, int(seconds * fps) - 1)

    def __call__(self, step: int, out_mp4: Path, title: str, draw, legend: str = ""):
        if self.render is not None and step not in self.render:
            return
        from tqdm import tqdm
        frames, _ = vh.frames_of(self.video, self.cfg["video"])
        tmp = self.root.parent / f"_tmp_{os.getpid()}_{step:02d}.mp4"   # VideoWriter (Windows) không ghi được đường dẫn có dấu
        vw = None
        a = time.time()
        for t, f in tqdm(frames, total=self.last + 1, desc=out_mp4.name, unit="frame"):
            if t > self.last:
                break
            img = draw(t, f) if draw else f
            if self.scale != 1.0 and img.shape[1] > 1000:
                img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            img = np.ascontiguousarray(img)
            bar = np.zeros((26, img.shape[1], 3), np.uint8)
            label(bar, f"{title} | frame {t} | {t / self.fps:6.1f} s", 6, 18, (255, 255, 255), 0.55)
            img = np.vstack([bar, img])
            if legend:
                lb = np.zeros((22, img.shape[1], 3), np.uint8)
                label(lb, legend, 6, 16, (220, 220, 220), 0.45)
                img = np.vstack([img, lb])
            if vw is None:
                h, w = img.shape[:2]
                vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w - w % 2, h - h % 2))
                if not vw.isOpened():
                    print(f"⚠️  không mở được VideoWriter cho {out_mp4}")
                    return
            vw.write(img[: img.shape[0] - img.shape[0] % 2, : img.shape[1] - img.shape[1] % 2])
        if vw is not None:
            vw.release()
            os.replace(tmp, out_mp4)
            print(f"   -> {out_mp4}  ({time.time() - a:.0f} s)")


def by_frame(df: pd.DataFrame) -> dict:
    return {int(f): g for f, g in df.groupby("frame_id")}


def draw_tracks(groups: dict, col_fn, text_fn, th_fn=None):
    def draw(t, f):
        g = groups.get(t)
        if g is None:
            return f
        for r in g.itertuples():
            c = col_fn(r)
            box(f, (r.x1, r.y1, r.x2, r.y2), c, th_fn(r) if th_fn else 2)
            label(f, text_fn(r), r.x1, r.y1 - 4, c)
        return f
    return draw


# ───────────────────────── các bước ─────────────────────────
def step_scan(video: Path, cfg: dict, root: Path, rescan: bool) -> tuple[Path, dict]:
    d = root / "00_scan"
    key = vh.scan_key(cfg)
    main_seq = Path(cfg["output_dir"]) / video.stem / "seq"
    for cand in (d, main_seq):
        done = cand / "scan_done.json"
        if not rescan and done.exists() and json.loads(done.read_text(encoding="utf-8")) == key:
            if cand != d:
                shutil.rmtree(d, ignore_errors=True)
                shutil.copytree(cand, d)
                print(f"00 scan: dùng lại kết quả quét {cand} (cấu hình scan không đổi; --rescan để quét lại)")
            else:
                print("00 scan: dùng lại 00_scan/")
            si = d / "scan_info.json"
            info = json.loads(si.read_text(encoding="utf-8")) if si.exists() else {}
            if "video" not in info:
                seqinfo = json.loads((d / "seqinfo.json").read_text(encoding="utf-8"))
                info = {"n_frames": seqinfo["n_frames"], "video": seqinfo["video_info"]}
            return d, {**info, "reused_from": str(cand)}
    print("00 scan: quét video (YOLO + ReID + GMC + NBJW, cần GPU)")
    shutil.rmtree(d, ignore_errors=True)
    T = defaultdict(float)
    info = vh.run_scan(video, cfg, d, T)
    info["time_s"] = {k: round(v, 1) for k, v in T.items()}
    (d / "scan_info.json").write_text(json.dumps(info, default=float), encoding="utf-8")
    (d / "scan_done.json").write_text(json.dumps(key), encoding="utf-8")
    return d, info


def dets_table(dets: dict, team: dict | None = None) -> pd.DataFrame:
    rows = []
    for f in sorted(dets):
        tm = team.get(f) if team else None
        for i, d in enumerate(dets[f]):
            rows.append((f, i, *d.bbox, d.conf, d.class_name, int(tm[i]) if tm is not None else -9))
    df = pd.DataFrame(rows, columns=["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf", "class", "team"])
    return df.drop(columns="team") if team is None else df


def step_detect(seq, out: Path, R: Renderer) -> dict:
    df = dets_table(seq.dets_by_frame)
    df.to_csv(out / "detections.csv", index=False, float_format="%.2f")
    per = df.groupby(["frame_id", "class"]).size().unstack(fill_value=0).reindex(range(seq.n_frames), fill_value=0)
    per.to_csv(out / "per_frame_counts.csv")
    hi = df[df.conf >= 0.4]
    st = {"n_boxes": len(df), "boxes_per_frame": round(len(df) / max(1, seq.n_frames), 1),
          "by_class": df["class"].value_counts().to_dict(), "by_class_conf>=0.4": hi["class"].value_counts().to_dict(),
          "frames_without_boxes": int((per.sum(axis=1) == 0).sum()),
          "conf_quantiles": {q: round(float(df.conf.quantile(q)), 3) for q in (0.1, 0.5, 0.9)} if len(df) else {}}

    def draw(t, f):
        for d in seq.dets_by_frame.get(t, []):
            c = CLASS_COL.get(d.class_name, (150, 150, 150))
            box(f, d.bbox, c, 2 if d.conf >= 0.4 else 1)
            label(f, f"{d.class_name[:3]} {d.conf:.2f}", d.bbox[0], d.bbox[1] - 4, c, 0.6)
        return f
    R(1, out / "01_detect.mp4", "01 YOLO tho", draw,
      "xanh la=player  cam=goalkeeper  hong=referee  trang=ball | box manh = conf < 0.4")
    return st


def step_homography(seq, scan_dir: Path, out: Path, R: Renderer) -> dict:
    from soccer_tracking.homography.pitch import Minimap, draw_template_on_frame
    H = seq.H
    n = seq.n_frames
    nb = json.loads((scan_dir / "H_nbjw.json").read_text(encoding="utf-8"))
    src = np.array(nb.get("per_frame_src", [0] * n))
    kp = {int(r["frame"]): r for r in nb.get("nbjw", [])}
    cuts = [s["start"] for s in json.loads((scan_dir / "H_info.json").read_text(encoding="utf-8")).get("shots", [])]
    w, h = seq.info.get("width", 1920), seq.info.get("height", 1080)
    centre = np.array([w / 2, h * 0.75, 1.0])                  # điểm giữa nửa dưới ảnh (luôn là mặt cỏ)
    rows, prev = [], None
    for t in range(n):
        Ht = H[t] if H is not None else np.full((3, 3), np.nan)
        ok = bool(np.all(np.isfinite(Ht)))
        X = Y = jump = np.nan
        n_out = n_p = 0
        if ok:
            q = Ht @ centre
            X, Y = q[:2] / q[2]
            if prev is not None and t not in cuts:
                jump = float(np.hypot(X - prev[0], Y - prev[1]))
            prev = (X, Y)
            for d in seq.dets_by_frame.get(t, []):
                if d.class_name == "ball":
                    continue
                p = Ht @ np.array([(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3], 1.0])
                Xm, Ym = p[:2] / p[2]
                n_p += 1
                n_out += not (-2 <= Xm <= 107 and -2 <= Ym <= 70)
        else:
            prev = None
        k = kp.get(t, {})
        rows.append({"frame_id": t, "h_src": int(src[t]) if t < len(src) else 0, "h_src_name": H_SRC.get(
            int(src[t]) if t < len(src) else 0)[0], "shot_cut": int(t in cuts), "nbjw_ok": k.get("ok"),
            "nbjw_n_kp": k.get("n_kp"), "nbjw_rep_err": k.get("rep_err"), "view_X_m": X, "view_Y_m": Y,
            "view_jump_m": jump, "n_people": n_p, "n_feet_off_pitch": n_out})
    df = pd.DataFrame(rows)
    df.to_csv(out / "h_per_frame.csv", index=False, float_format="%.3f")
    bad = df[(df.view_jump_m > 2.0) | (df.h_src == 0)]
    bad.to_csv(out / "h_suspect_frames.csv", index=False, float_format="%.3f")
    ok_kp = [r for r in kp.values() if r.get("ok")]
    st = {"H_coverage": round(float((df.h_src > 0).mean()), 3),
          "h_src_counts": df.h_src_name.value_counts().to_dict(), "n_shots": len(cuts),
          "nbjw_ok": round(len(ok_kp) / max(1, len(kp)), 3),
          "nbjw_rep_err_median": round(float(np.median([r["rep_err"] for r in ok_kp])), 2) if ok_kp else None,
          "view_jump_m_p50_p99_max": [round(float(df.view_jump_m.quantile(q)), 2) for q in (0.5, 0.99, 1.0)],
          "frames_jump_gt_2m": int((df.view_jump_m > 2.0).sum()),
          "feet_off_pitch_ratio": round(float(df.n_feet_off_pitch.sum() / max(1, df.n_people.sum())), 3)}

    mm = Minimap(scale=4)

    def draw(t, f):
        Ht = H[t] if H is not None else None
        s = int(src[t]) if t < len(src) else 0
        name, c = H_SRC.get(s, H_SRC[0])
        if Ht is not None and np.all(np.isfinite(Ht)):
            img = draw_template_on_frame(f, Ht, color=c, thickness=2)
            try:
                top = mm.warp_frame(f, Ht, 0.55)
            except cv2.error:
                top = mm.base()
            feet = []
            for d in seq.dets_by_frame.get(t, []):
                if d.class_name == "ball":
                    continue
                p = Ht @ np.array([(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3], 1.0])
                feet.append((p[:2] / p[2], CLASS_COL.get(d.class_name, (150, 150, 150))))
            for xy, cc in feet:
                mm.draw_points(top, [xy], radius=4, color=cc)
        else:
            img, top = f, mm.base()
        hh, ww = top.shape[:2]
        sc = min(1.0, img.shape[1] * 0.38 / ww)
        top = cv2.resize(top, None, fx=sc, fy=sc)
        hh, ww = top.shape[:2]
        img[-hh - 10:-10, -ww - 10:-10] = top
        jm = df.view_jump_m.iat[t]
        label(img, f"H: {name}" + (f" | NBJW rep_err {kp[t]['rep_err']:.1f}px" if t in kp and kp[t].get('ok') else
                                   (" | NBJW that bai" if t in kp else "")) +
              (f" | nhay {jm:.1f} m" if np.isfinite(jm) else "") + (" | CAT CANH" if t in cuts else ""),
              10, 40, c, 0.8)
        return img
    R(2, out / "02_homography.mp4", "02 Homography", draw,
      "vach sau: xanh=ghep trung vi  vang=NBJW gan nhat  cam=GMC neo xa  do=khong co H | minimap: anh chieu xuong san + chan")
    return st


def step_team(video: Path, cfg: dict, scan_dir: Path, out: Path, R: Renderer, vinfo: dict) -> dict:
    from soccer_tracking.datasets.seq import load_seq
    from soccer_tracking.team.color_roles import relabel_dets
    st = vh.run_team(video, cfg, scan_dir, vinfo)
    g = scan_dir.parent / "team_gallery.jpg"
    if g.exists():
        shutil.move(str(g), str(out / "team_gallery.jpg"))
    seq = load_seq(scan_dir)
    before = {f: [d.class_name for d in lst] for f, lst in seq.dets_by_frame.items()}
    by_color = (cfg.get("team") or {}).get("method", "color") == "color"
    n_rel = relabel_dets(seq.dets_by_frame, seq.team_by_frame) if by_color else 0
    df = dets_table(seq.dets_by_frame, seq.team_by_frame)
    df.insert(7, "class_detector", [c for f in sorted(before) for c in before[f]])
    df.to_csv(out / "team_per_box.csv", index=False, float_format="%.2f")
    people = df["class"] != "ball"
    st = {**st, "boxes_relabeled_by_color": int(n_rel),
          "team_share": {TEAM_NAME[k]: round(float(v), 3) for k, v in
                         df[people].team.value_counts(normalize=True).items()},
          "class_change": df[people & (df["class"] != df.class_detector)].groupby(
              ["class_detector", "class"]).size().to_dict()}
    st["class_change"] = {f"{a}->{b}": int(v) for (a, b), v in st["class_change"].items()}

    def draw(t, f):
        tm = seq.team_by_frame.get(t) if seq.team_by_frame else None
        for i, d in enumerate(seq.dets_by_frame.get(t, [])):
            if d.class_name == "ball":
                continue
            k = int(tm[i]) if tm is not None else -1
            c = TEAM_COL.get(k, TEAM_COL[-1])
            box(f, d.bbox, c, 2 if d.conf >= 0.4 else 1)
            old = before[t][i]
            txt = TEAM_NAME.get(k, "?") + ("" if old == d.class_name else f" {old[:3]}->{d.class_name[:3]}")
            label(f, txt, d.bbox[0], d.bbox[1] - 4, c, 0.65)
        return f
    R(3, out / "03_team.mp4", "03 Chia doi theo mau ao", draw,
      "do=doi A  xanh=doi B  vang=khac (trong tai/thu mon)  xam=khong ro | 'ref->pla' = class detector da sua theo mau")
    return st


def step_filter(inp: dict, cfg: dict, out: Path, R: Renderer) -> dict:
    fc = cfg.get("filter") or {}
    before = {f: [(d.bbox, d.class_name, d.conf) for d in lst] for f, lst in inp["dets"].items()}
    st = vh.filter_dets(inp, fc) if fc.get("enabled", True) else {"enabled": False}
    removed = {}
    rows = []
    iou_t, ios_t = float(fc.get("dup_iou", 0.6)), float(fc.get("dup_ios", 0.85))
    for f, lst in before.items():
        kept = {tuple(np.round(d.bbox, 2)) for d in inp["dets"].get(f, [])}
        gone = [x for x in lst if tuple(np.round(x[0], 2)) not in kept]
        if not gone:
            continue
        kb = np.array([d.bbox for d in inp["dets"].get(f, [])], float).reshape(-1, 4)
        rr = []
        for b, c, cf in gone:
            why = "OUT"
            if len(kb):
                U, M = vh._box_overlap(np.vstack([np.array(b, float)[None], kb]))
                if (U[0, 1:] > iou_t).any() or (M[0, 1:] > ios_t).any():
                    why = "DUP"
            rr.append((b, c, cf, why))
            rows.append((f, *b, cf, c, why))
        removed[f] = rr
    pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "conf", "class", "reason"]).to_csv(
        out / "removed.csv", index=False, float_format="%.2f")

    def draw(t, f):
        for d in inp["dets"].get(t, []):
            if d.class_name != "ball":
                box(f, d.bbox, (40, 200, 40), 1)
        for b, c, cf, why in removed.get(t, []):
            col = (0, 0, 255) if why == "DUP" else (0, 140, 255)
            box(f, b, col, 3)
            label(f, f"{why} {c[:3]} {cf:.2f}", b[0], b[3] + 18, col, 0.65)
        return f
    R(4, out / "04_filter.mp4", "04 Loc box truoc tracker", draw,
      "xanh manh = box giu lai | do DUP = trung voi box khac (giu conf cao hon) | cam OUT = chan ngoai san")
    return st


def step_tracks(inp: dict, cfg: dict, root: Path, R: Renderer, n_rel: int) -> tuple[pd.DataFrame, dict]:
    """Bước 5-8: tracker -> cắt theo màu áo -> nối ReID -> nội suy (cùng logic run_track)."""
    from soccer_tracking.gsr.track import class_names
    from soccer_tracking.io import save_tracks_csv
    from soccer_tracking.tracking.merge import merge_tracks
    from soccer_tracking.tracking.postprocess import postprocess_tracks
    from soccer_tracking.tracking.registry import load_tracker_config, resolve
    from soccer_tracking.tracking.run import proxy_stats, run_one
    fc = cfg.get("filter") or {}
    n, fps = inp["n"], inp["fps"]
    tcfg = load_tracker_config(ROOT / "configs" / "tracker.yaml")
    name = cfg.get("tracker", "gnn_reid")
    spec = resolve(tcfg, name)
    if spec.get("type") == "gnn" and cfg["models"].get("gnn"):
        spec["checkpoint"] = cfg["models"]["gnn"]
    common = {**tcfg.get("common", {}), "classes": vh.CLASSES}
    S = {}

    # 05 tracker
    d5 = root / "05_track_raw"
    d5.mkdir(exist_ok=True)
    a = time.time()
    df, _ = run_one(inp, name, spec, common, "class")
    S["05_track_raw"] = {"tracker": name, "time_s": round(time.time() - a, 1), **proxy_stats(df, n, fps)}
    save_tracks_csv(df, d5 / "tracks_raw.csv")
    R(5, d5 / "05_track_raw.mp4", f"05 Tracker {name}",
      draw_tracks(by_frame(df), lambda r: id_color(r.track_id), lambda r: str(r.track_id)),
      "moi ID mot mau | xem: ID doi so khi cau thu khong doi = loi tracker")

    # 06 cắt theo màu áo
    d6 = root / "06_team_split"
    d6.mkdir(exist_ok=True)
    tc = cfg.get("team") or {}
    per_tl = inp.get("color") is not None
    centers, tinfo = vh.team_centers(df, inp, tc) if per_tl else (None, {})
    rows_team = vh.box_team_nearest(df, tinfo, centers) if centers is not None else \
        vh.det_team_rows(df, inp["dets"], inp.get("team"))
    split_on = fc.get("enabled", True) and fc.get("team_split", True)
    df_s, n_split = vh.split_by_team(df, rows_team, int(fc.get("team_split_min", 25))) if split_on else (df, 0)
    first_new = int(df.track_id.max()) + 1 if len(df) else 0
    chg = df_s.track_id.to_numpy() != df.track_id.to_numpy()
    log = pd.DataFrame({"new_id": df_s.track_id[chg], "old_id": df.track_id[chg], "frame_id": df.frame_id[chg]})
    log = log.groupby(["new_id", "old_id"]).frame_id.agg(["min", "max", "size"]).reset_index() \
        .rename(columns={"min": "first_frame", "max": "last_frame", "size": "n_frames"})
    log.to_csv(d6 / "splits.csv", index=False)
    out6 = df_s.copy()
    out6["det_team"] = rows_team
    out6.to_csv(d6 / "tracks_split.csv", index=False, float_format="%.3f")
    tl = None
    if centers is not None:
        df_s, tl = vh.tracklet_labels(df_s, inp, centers, tinfo["_scale"], tc)
        tl.to_csv(d6 / "tracklet_teams.csv", index=False)
    S["06_team_split"] = {"enabled": bool(split_on), "n_splits": int(n_split), **proxy_stats(df_s, n, fps)}
    if tl is not None:
        S["06_team_split"]["team_per_tracklet"] = {
            **{k: v for k, v in tinfo.items() if not k.startswith("_")},
            "tracklets_by_role": tl.role.value_counts().to_dict(),
            "referee_by_detector_to_player": int(((tl.role_detector == "referee") & (tl.role == "player")).sum())}
    if tl is not None:                      # màu video 06 = đội theo tracklet (vàng = trọng tài/khác)
        out6 = df_s.copy()
        out6["det_team"] = df_s.team_id.to_numpy()
        out6.to_csv(d6 / "tracks_split.csv", index=False, float_format="%.3f")
    old_of = dict(zip(log.new_id, log.old_id))
    g6 = by_frame(out6)
    R(6, d6 / "06_team_split.mp4", "06 Cat track khi doi mau ao",
      draw_tracks(g6, lambda r: TEAM_COL.get(int(r.det_team), TEAM_COL[-1]),
                  lambda r: f"{r.track_id}" + (f"* (tu {old_of[r.track_id]})" if r.track_id >= first_new else ""),
                  lambda r: 4 if r.track_id >= first_new else 2),
      "mau = doi cua box (do A, xanh B, vang khac, xam ?) | ID* = track moi tao do mau ao doi")

    # 07 nối ReID
    d7 = root / "07_merge"
    d7.mkdir(exist_ok=True)
    a = time.time()
    mp = ROOT / "configs" / "merge.yaml"
    mcfg = yaml.safe_load(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    cn = class_names(inp["dets"])
    feat = inp["reid"] if mcfg.get("feature", "reid") == "reid" else inp["app"]
    margs = {**mcfg, "thresh": float(cfg.get("merge_thresh", 0.6)), "fps": fps}
    src = df_s.reset_index(drop=True).copy()
    src["_row"] = np.arange(len(src))
    if split_on:
        tt = pd.Series(src.team_id.to_numpy() if tl is not None else
                       vh.det_team_rows(src, inp["dets"], inp.get("team")), index=src.index)
        grp = src.track_id.map(tt[tt.isin([0, 1])].groupby(src.track_id).agg(
            lambda r: int(r.value_counts().idxmax()))).fillna(-1)
        parts, mst = [], {"n_ids_before": int(src.track_id.nunique()), "n_merged": 0}
        for _, g in src.groupby(grp):
            m_, st_ = merge_tracks(g.reset_index(drop=True), inp["dets"], feat, cn, **margs)
            parts.append(m_)
            mst["n_merged"] += int(st_.get("n_merged", 0))
        merged = pd.concat(parts).sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
        mst["n_ids_after"] = int(merged.track_id.nunique())
    else:
        merged, mst = merge_tracks(src, inp["dets"], feat, cn, **margs)
    old = src.track_id.to_numpy()[merged["_row"].to_numpy()]
    mlog = pd.DataFrame({"new_id": merged.track_id, "old_id": old, "frame_id": merged.frame_id})
    mlog = mlog.groupby(["new_id", "old_id"]).frame_id.agg(["min", "max", "size"]).reset_index() \
        .rename(columns={"min": "first_frame", "max": "last_frame", "size": "n_frames"})
    mlog[mlog.groupby("new_id").old_id.transform("size") > 1].to_csv(d7 / "merges.csv", index=False)
    merged["old_id"] = old
    merged = merged.drop(columns="_row")
    merged.to_csv(d7 / "tracks_merged.csv", index=False, float_format="%.3f")
    S["07_merge"] = {**mst, "time_s": round(time.time() - a, 1), **proxy_stats(merged, n, fps)}
    R(7, d7 / "07_merge.mp4", "07 Noi ID bang ReID",
      draw_tracks(by_frame(merged), lambda r: id_color(r.track_id),
                  lambda r: f"{r.track_id}" + (f" <-{r.old_id}" if r.old_id != r.track_id else ""),
                  lambda r: 3 if r.old_id != r.track_id else 2),
      "'12 <-37' = doan cua ID 37 da duoc noi vao ID 12 | noi sai: 2 nguoi khac nhau cung 1 ID")
    merged = merged.drop(columns="old_id")

    # 08 nội suy
    d8 = root / "08_interp"
    d8.mkdir(exist_ok=True)
    final, pst = postprocess_tracks(merged, max_gap=int(cfg.get("interp_max_gap", 25)), fps=fps)
    final.to_csv(d8 / "tracks.csv", index=False, float_format="%.3f")
    S["08_interp"] = {**pst, **proxy_stats(final, n, fps)}
    S["filter_relabel"] = {"class_relabel_by_color": int(n_rel)}
    R(8, d8 / "08_interp.mp4", "08 Noi suy khe ngan",
      draw_tracks(by_frame(final), lambda r: id_color(r.track_id),
                  lambda r: f"{r.track_id}" + (" i" if getattr(r, "is_interp", 0) else ""),
                  lambda r: 1 if getattr(r, "is_interp", 0) else 2),
      "box manh + 'i' = vi tri noi suy (khong co detection)")
    return final, S


def step_roles(final: pd.DataFrame, cfg: dict, scan_dir: Path, out: Path, R: Renderer, fps: float) -> dict:
    tc = cfg.get("team") or {}
    by_color = tc.get("method", "color") == "color"
    roles = vh.track_roles(final, scan_dir, by_color, by_color and bool(tc.get("per_tracklet", False)))
    if (cfg.get("roles") or {}).get("by_position", True):
        roles = vh.fix_roles(final, roles, cfg.get("roles") or {})
    else:
        roles["role_detector"] = roles.role
    min_frames = int(round(float(cfg["players"].get("min_seconds", 10)) * fps))
    L = final.groupby("track_id").size().rename("n_frames")
    roles = roles.merge(L, left_on="track_id", right_index=True, how="left")
    roles["kept"] = (roles.role == "player") & (roles.n_frames >= min_frames)
    roles["reason"] = np.where(roles.kept, "giu", np.where(roles.role != "player", "vai tro " + roles.role,
                                                           "ngan hon min_seconds"))
    roles.to_csv(out / "track_roles.csv", index=False)
    info = roles.set_index("track_id")
    st = {"n_tracks": len(roles), "by_role": roles.role.value_counts().to_dict(),
          "role_changed_by_position": int((roles.role != roles.role_detector).sum()),
          "players_kept": int(roles.kept.sum()), "players_short_dropped": int(
              ((roles.role == "player") & ~roles.kept).sum()),
          "kept_by_team": {TEAM_NAME.get(k, "?"): int(v) for k, v in roles[roles.kept].team.value_counts().items()}}

    def col(r):
        if r.track_id not in info.index or not info.at[r.track_id, "kept"]:
            return (130, 130, 130)
        return TEAM_COL.get(int(info.at[r.track_id, "team"]), TEAM_COL[-1])

    def txt(r):
        if r.track_id not in info.index:
            return f"{r.track_id} ?"
        x = info.loc[r.track_id]
        t = f"{r.track_id}{ROLE_TAG.get(x.role, ' ' + str(x.role))}"
        if x.role != x.role_detector:
            t += f" (det:{str(x.role_detector)[:3]})"
        if x.role == "player" and not x.kept:
            t += " ngan"
        return t
    R(9, out / "09_roles.mp4", "09 Vai tro track", draw_tracks(by_frame(final), col, txt),
      "do/xanh = cau thu doi A/B duoc ve heatmap | xam = bi loai (GK, R=trong tai, ma, ngan) | (det:x) = sua theo vi tri")
    return st


def step_heat(video: Path, cfg: dict, scan_dir: Path, final: pd.DataFrame, out: Path, R: Renderer,
              vinfo: dict) -> dict:
    from soccer_tracking.homography.pitch import Minimap
    final.to_csv(out / "tracks.csv", index=False, float_format="%.3f")
    st = vh.run_heat(video, cfg, scan_dir, out, vinfo)
    pl = pd.read_csv(out / "tracks_players.csv")
    team = pl.groupby("track_id").team_id.first().to_dict()
    g = by_frame(pl)
    fps = float(vinfo["fps"])
    trail = int(2 * fps)
    pos = {tid: gg.set_index("frame_id")[["X_m", "Y_m"]] for tid, gg in pl.groupby("track_id")}
    mm = Minimap(scale=8)

    def draw(t, f):
        top = mm.base()
        rows = g.get(t)
        if rows is not None:
            trajs = {}
            for tid in rows.track_id.unique():
                p = pos[tid]
                trajs[tid] = p.loc[(p.index > t - trail) & (p.index <= t)].to_numpy(float)
            mm.draw_trajectories(top, trajs, team, thickness=2)
            mm.draw_points(top, rows[["X_m", "Y_m"]].to_numpy(float), [team.get(i, -1) for i in rows.track_id],
                           labels=rows.track_id.tolist())
            for r in rows.itertuples():
                c = TEAM_COL.get(team.get(r.track_id, -1), TEAM_COL[-1])
                box(f, (r.x1, r.y1, r.x2, r.y2), c, 2)
                label(f, str(r.track_id), r.x1, r.y1 - 4, c)
        w = top.shape[1]
        fr = cv2.resize(f, (w, int(f.shape[0] * w / f.shape[1])))
        return np.vstack([fr, top])
    R(10, out / "10_heatmap.mp4", "10 Cau thu duoc ve heatmap", draw,
      "tren: video | duoi: vi tri tren san + vet 2 s | ID khop voi heatmap/players/player_XXX")
    return st


# ───────────────────────── điều phối ─────────────────────────
GUIDE = {
    "00_scan": "Dữ liệu quét (bbox, ReID, H). Không có video.",
    "01_detect": "Box thiếu (cầu thủ không có box), box thừa (khán giả, quảng cáo), sai class (áo đen bị gọi referee).",
    "02_homography": "Vạch sân vẽ lại phải trùng vạch thật; minimap ảnh chiếu phải thẳng. "
                     "Xem h_suspect_frames.csv (H nhảy > 2 m/frame hoặc không có H).",
    "03_team": "Mỗi đội một màu ổn định; trọng tài/thủ môn màu vàng. Xem team_gallery.jpg.",
    "04_filter": "Box đỏ/cam là box bị bỏ. Bỏ nhầm cầu thủ thật -> lỗi ở bộ lọc (filter.* trong config).",
    "05_track_raw": "ID đổi số khi cầu thủ vẫn liên tục, hoặc hai cầu thủ đổi ID cho nhau -> lỗi tracker.",
    "06_team_split": "ID* là track bị cắt vì màu áo đổi. Cắt nhầm (cùng một người) -> team_split_min / chia đội.",
    "07_merge": "'A <-B' là nối. Nối hai người khác nhau -> merge_thresh cao hơn; quá ít nối -> thấp hơn.",
    "08_interp": "Box 'i' là nội suy; nội suy chạy sai hướng -> interp_max_gap nhỏ hơn.",
    "09_roles": "Cầu thủ bị xám (bị loại) hoặc trọng tài/thủ môn có màu đội -> lỗi vai trò (roles.* trong config).",
    "10_heatmap": "Chấm trên minimap phải đi theo cầu thủ thật; heatmap trong heatmap/players/.",
}


def write_readme(root: Path, clip: str, rep: dict):
    L = [f"# Từng bước: {clip}", "", "Mỗi thư mục là đầu ra ngay sau một bước. Xem video theo thứ tự; bước đầu tiên "
         "thấy lỗi là nơi lỗi bắt đầu (các bước sau chỉ kế thừa).", ""]
    for k, g in GUIDE.items():
        if k not in rep:
            continue
        L += [f"## {k}", "", f"Xem gì: {g}", ""]
        for kk, v in rep[k].items():
            L.append(f"- {kk}: {json.dumps(v, ensure_ascii=False, default=str)[:600]}")
        L.append("")
    (root / "README.md").write_text("\n".join(L), encoding="utf-8")


def process(video: Path, cfg: dict, args) -> Path:
    from soccer_tracking.datasets.seq import load_seq
    from soccer_tracking.team.color_roles import relabel_dets
    from soccer_tracking.tracking.run import load_seq_inputs
    root = Path(str(Path(cfg["output_dir"])) + "_steps") / video.stem
    root.mkdir(parents=True, exist_ok=True)
    for p in root.parent.glob("_tmp_*.mp4"):
        try:
            p.unlink()
        except OSError:
            pass
    rep: dict = {}
    T: dict = {}

    def done(k, a):
        T[k] = round(time.time() - a, 1)
        (root / "steps.json").write_text(json.dumps({"steps": rep, "time_s": T}, ensure_ascii=False, indent=1,
                                                    default=str), encoding="utf-8")
        write_readme(root, video.stem, rep)
        print(f"✓ {k}  ({T[k]} s)")

    a = time.time()
    scan_dir, info = step_scan(video, cfg, root, args.rescan)
    vinfo = info["video"]
    rep["00_scan"] = info
    done("00_scan", a)
    seq = load_seq(scan_dir)
    R = Renderer(video, cfg, seq.n_frames, seq.fps, root, args.scale, args.seconds, args.render)

    def sub(k):
        d = root / k
        d.mkdir(exist_ok=True)
        return d

    a = time.time()
    rep["01_detect"] = step_detect(seq, sub("01_detect"), R)
    done("01_detect", a)
    a = time.time()
    rep["02_homography"] = step_homography(seq, scan_dir, sub("02_homography"), R)
    done("02_homography", a)
    a = time.time()
    rep["03_team"] = step_team(video, cfg, scan_dir, sub("03_team"), R, vinfo)
    done("03_team", a)

    a = time.time()
    inp = load_seq_inputs(scan_dir, "dynamic", False)
    tc = cfg.get("team") or {}
    if tc.get("method", "color") == "color" and tc.get("per_tracklet", False):
        vh.add_color_inputs(inp, scan_dir)
    rep["04_filter"] = step_filter(inp, cfg, sub("04_filter"), R)
    by_color = (cfg.get("team") or {}).get("method", "color") == "color"
    n_rel = relabel_dets(inp["dets"], inp.get("team")) if by_color else 0
    done("04_filter", a)

    a = time.time()
    final, S = step_tracks(inp, cfg, root, R, n_rel)
    rep.update(S)
    done("05-08_track", a)

    a = time.time()
    rep["09_roles"] = step_roles(final, cfg, scan_dir, sub("09_roles"), R, seq.fps)
    done("09_roles", a)
    a = time.time()
    rep["10_heatmap"] = step_heat(video, cfg, scan_dir, final, sub("10_heatmap"), R, vinfo)
    done("10_heatmap", a)
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline video theo từng bước, mỗi bước 1 video + dữ liệu riêng")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--video", type=Path, nargs="+", required=True)
    ap.add_argument("--rescan", action="store_true", help="quét lại YOLO/ReID/NBJW dù đã có kết quả")
    ap.add_argument("--render", default="all", help="bước xuất video, vd 1,2,5 (mặc định all; none = không xuất)")
    ap.add_argument("--scale", type=float, default=0.67, help="tỉ lệ thu nhỏ video xuất (1080p * 0.67 = 720p)")
    ap.add_argument("--seconds", type=float, default=None, help="chỉ xuất video N giây đầu")
    a = ap.parse_args(argv)
    a.render = None if a.render == "all" else (set() if a.render == "none" else
                                              {int(x) for x in a.render.split(",") if x.strip()})
    cfg = vh.load_cfg(a.config)
    vids = [p.resolve() for p in a.video]
    os.chdir(ROOT)
    fail = []
    for v in vids:
        print(f"== {v.name}")
        try:
            r = process(v, cfg, a)
            print(f"\n✅ {v.name} -> {r}  (đọc README.md trong đó)")
        except Exception as e:
            import traceback
            traceback.print_exc()
            fail.append(f"{v.name}: {e}")
    if fail:
        print("\n❌ lỗi:\n  " + "\n  ".join(fail))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
