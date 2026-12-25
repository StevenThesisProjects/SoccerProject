"""Đo nhanh một cấu hình tracking trên 12 video valid (YOLO + H kp + ReID): track -> nối ReID -> hậu xử lý -> chấm.

Dùng để chọn tham số (tracker, ngưỡng nối, nội suy / làm mượt) mà không đụng vào test. Một lệnh in ra một bảng:
HOTA / AssA / DetA / IDF1 / IDSW trên sân (pitch_loc) + heatmap (all_sim, best_sim = heatmap từng cầu thủ, coverage, purity).

    python scripts/quick_valid.py --tracker B_pitch --merge 0.6 --max-gap 0 10 25 --smooth 0 9
    python scripts/quick_valid.py --tracker B_pitch --set max_age=50 match_thresh=0.8 --tag a50m80

Tên kết quả: <tracker>[-<tag>][_mr<ngưỡng>][_g<gap>s<cửa sổ>l<min_len>]. Mọi biến thể đã chạy được giữ trong
<out>/tracks và <out>/predictions; bảng gộp mọi lần chạy ở <out>/results/quick_<split>.csv (chạy lại tên cũ = ghi đè).
Chia đội theo tracklet (`--team-tracklet`, cần det_color.npy trong seq: scripts/sn_det_color.py) trước khi nối:
màu áo trung vị theo tracklet -> K-means 2 đội -> cắt track khi đội đổi hẳn -> team_id của tracklet -> nối ReID
chỉ trong cùng đội. Giống pipeline video (video_heatmap.run_track), nhưng giữ class của detector. Tên thêm "-tt".
ReID v2 (reid/train_mt.py, trích bằng reid.extract --name reid_v2.npy --team-name team_emb.npy):
    --merge-feat reid_v2.npy   nối ReID bằng đặc trưng v2 (GNN vẫn dùng reid.npy v1 vì GNN train trên v1); tên "-r2"
    --team-feat team_emb.npy   chia đội bằng vector đội của v2 thay cho màu áo (cần --team-tracklet); tên "-te"
Chấm test (chỉ cấu hình đã chọn trên valid):
    python scripts/quick_valid.py --split test --seqs outputs/soccernet_test/yolo_reid_test/seqs/test \
        --out outputs/track_tune/test --tracker B_pitch B_tuned --merge 0.6 --keep-unmerged --max-gap 0 25
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soccer_tracking.datasets.seq import load_seq, seq_dirs  # noqa: E402
from soccer_tracking.gsr.evaluate import evaluate_variant  # noqa: E402
from soccer_tracking.gsr.format import tracks_to_predictions, write_predictions  # noqa: E402
from soccer_tracking.gsr.track import class_names, track_sequence  # noqa: E402
from soccer_tracking.io import load_tracks_csv, save_tracks_csv  # noqa: E402
from soccer_tracking.tracking.merge import merge_tracks  # noqa: E402
from soccer_tracking.tracking.postprocess import postprocess_tracks  # noqa: E402
from soccer_tracking.tracking.registry import load_tracker_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("heatmap_accuracy", ROOT / "scripts" / "heatmap_accuracy.py")
hm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hm)
_vspec = importlib.util.spec_from_file_location("video_heatmap", ROOT / "scripts" / "video_heatmap.py")
vh = importlib.util.module_from_spec(_vspec)
_vspec.loader.exec_module(vh)

COLS = ["HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag", "all_sim", "best_sim", "coverage", "purity"]


def post_name(gap: int, win: int, min_len: int) -> str:
    return "" if (gap, win, min_len) == (0, 0, 0) else f"_g{gap}s{win}l{min_len}"


def _write(df, s, sn, cn, out: Path, name: str, seq: str, split: str):
    td = out / "tracks" / name / seq
    td.mkdir(parents=True, exist_ok=True)
    save_tracks_csv(df, td / "tracks.csv")
    preds = tracks_to_predictions(df, s.H, sn["image_ids"], sn["video_id"], cn)
    write_predictions(preds, out / "predictions" / f"SoccerNetGS-{split}" / name / f"{seq}.json")


def team_tracklet(tr: pd.DataFrame, s, seq_dir: Path, tc: dict) -> tuple[pd.DataFrame, dict]:
    """Đội theo tracklet (video_heatmap.team_centers / box_team_nearest / split_by_team / tracklet_labels).
    Class của detector giữ nguyên (detector đã train trên SoccerNet), chỉ ghi team_id: 0/1 cầu thủ, 2 "khác"."""
    from soccer_tracking.datasets.seq import _per_frame, _rows_order
    feat = tc.get("feat")
    p = seq_dir / (feat or "det_color.npy")
    if not p.exists():
        raise FileNotFoundError(f"thiếu {p} (chạy scripts/sn_det_color.py hoặc reid.extract --team-name)")
    C = np.load(p).astype(np.float32)
    if feat:   # vector đội (chuẩn hoá L2) -> thang gần màu Lab: cột 0 hằng (> 0 = "có màu"), nhân emb_scale
        ok = np.isfinite(C).all(1) & (np.abs(C).sum(1) > 0)          # box không đọc được ảnh -> "không có màu"
        C = np.c_[np.where(ok, 50.0, 0.0).astype(np.float32), float(tc.get("emb_scale", 20)) * np.nan_to_num(C)]
    inp = {"dets": s.dets_by_frame, "color": _per_frame(C, s.dets_by_frame, _rows_order(s.dets_by_frame)),
           "cls0": {f: [d.class_name for d in lst] for f, lst in s.dets_by_frame.items()}}
    tr = tr.reset_index(drop=True)
    centers, info = vh.team_centers(tr, inp, tc)
    if centers is None:
        return tr, {"error": info.get("error")}
    rows = vh.box_team_nearest(tr, info, centers)
    tr2, n_split = vh.split_by_team(tr, rows, int(tc.get("split_min", 25)))
    cls = tr2.class_id.copy()
    tr2, tl = vh.tracklet_labels(tr2.reset_index(drop=True), inp, centers, info["_scale"], tc)
    tr2["class_id"] = cls.to_numpy()
    return tr2, {"splits": n_split, "tracklets": len(tl)}


def run_seq(job) -> list[str]:
    """Một video: (track nếu cần) -> nối -> các biến thể hậu xử lý. Trả về tên đã ghi."""
    d, a, cfg, base_names = job
    d, out = Path(d), Path(a["out"])
    todo = [b for b in base_names if a["retrack"] or not (out / "tracks" / b / d.name / "tracks.csv").exists()]
    if todo:
        track_sequence(d, todo, cfg, out, a["split"])
    s = load_seq(d)
    sn = json.loads((d / "sn_frames.json").read_text(encoding="utf-8"))
    cn = class_names(s.dets_by_frame)
    mcfg = a["merge_cfg"]
    feat = s.reid_by_frame if mcfg.get("feature", "reid") == "reid" else s.app_by_frame
    if a["merge_feat"]:
        from soccer_tracking.datasets.seq import _per_frame, _rows_order
        feat = _per_frame(np.load(d / a["merge_feat"]).astype(np.float32), s.dets_by_frame,
                          _rows_order(s.dets_by_frame))
    written = []
    for b in base_names:
        tr = load_tracks_csv(out / "tracks" / b / d.name / "tracks.csv")
        if a["team_tl"] is not None:
            tr, _ = team_tracklet(tr, s, d, a["team_tl"])
            b = f"{b}-tt" + ("e" if a["team_tl"].get("feat") else "")
        if a["merge_feat"]:
            b = f"{b}-r2"
        stages = [(b, tr)]
        for th in a["merge"]:
            m, _ = merge_tracks(tr, s.dets_by_frame, feat, cn, **{**mcfg, "thresh": th, "fps": s.fps})
            name = f"{b}_m{'r' if mcfg.get('feature', 'reid') == 'reid' else 'h'}{round(th * 100):d}"
            stages.append((name, m))
        if a["merge"] and not a["keep_unmerged"]:
            stages = stages[1:]
        for name, df in stages:
            for gap, win, ml in itertools.product(a["max_gap"], a["smooth"], a["min_len"]):
                pn = name + post_name(gap, win, ml)
                p = df if pn == name else postprocess_tracks(df, max_gap=gap, smooth_window=win, min_len=ml,
                                                             fps=s.fps, **a["post_extra"])[0]
                _write(p, s, sn, cn, out, pn, d.name, a["split"])
                written.append(pn)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đo nhanh trên valid: track + nối ReID + hậu xử lý + chấm + heatmap")
    ap.add_argument("--data", type=Path, default=Path("data/SoccerNetGS"))
    ap.add_argument("--seqs", type=Path, default=Path("outputs/soccernet_test/yolo_reid_valid/seqs/valid"),
                    help="seq valid đã có detections + H_per_frame + reid.npy")
    ap.add_argument("--out", type=Path, default=Path("outputs/track_tune/valid"))
    ap.add_argument("--split", default="valid", help="test: chỉ để chấm cấu hình ĐÃ chọn trên valid")
    ap.add_argument("--tracker", nargs="+", default=["B_pitch"])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="ghi đè tham số tracker (cần --tag)")
    ap.add_argument("--tag", default="", help="hậu tố tên tracker khi dùng --set")
    ap.add_argument("--retrack", action="store_true", help="chạy lại tracker dù đã có tracks.csv")
    ap.add_argument("--merge", type=float, nargs="*", default=[0.6], help="ngưỡng nối ReID; bỏ trống = không nối")
    ap.add_argument("--merge-set", nargs="*", default=[], metavar="KEY=VAL", help="ghi đè configs/merge.yaml")
    ap.add_argument("--keep-unmerged", action="store_true", help="chấm cả bản chưa nối")
    ap.add_argument("--max-gap", type=int, nargs="+", default=[0], help="nội suy khe ≤ N frame (0 = tắt)")
    ap.add_argument("--smooth", type=int, nargs="+", default=[0], help="cửa sổ Savitzky-Golay (0 = tắt)")
    ap.add_argument("--min-len", type=int, nargs="+", default=[0], help="bỏ track < N frame (0 = giữ hết)")
    ap.add_argument("--post-set", nargs="*", default=[], metavar="KEY=VAL", help="tham số khác của postprocess")
    ap.add_argument("--variants", nargs="+", default=["pitch_loc"],
                    help="chế độ chấm của gsr.evaluate (pitch_loc pitch_role gs_hota image); bảng chính theo cái đầu")
    ap.add_argument("--team-tracklet", action="store_true",
                    help="chia đội theo tracklet trước khi nối (cần det_color.npy)")
    ap.add_argument("--team-set", nargs="*", default=[], metavar="KEY=VAL",
                    help="tham số chia đội (tracklet_lo, tracklet_hi, l_weight, tracklet_min_boxes, split_min...)")
    ap.add_argument("--team-feat", default=None, help="file vector đội trong seq (vd team_emb.npy) thay cho màu áo")
    ap.add_argument("--merge-feat", default=None, help="file đặc trưng ReID cho bước nối (vd reid_v2.npy)")
    ap.add_argument("--no-heatmap", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)

    def kv(items):
        import yaml
        return {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in items)}

    cfg = load_tracker_config(ROOT / "configs" / "tracker.yaml")
    names = list(a.tracker)
    if a.set:
        if not a.tag:
            ap.error("--set cần --tag")
        names = []
        for t in a.tracker:
            cfg["trackers"][f"{t}-{a.tag}"] = {"inherit": t, **kv(a.set)}
            names.append(f"{t}-{a.tag}")
    mp = ROOT / "configs" / "merge.yaml"
    import yaml
    mcfg = {**(yaml.safe_load(mp.read_text(encoding="utf-8")) if mp.exists() else {}), **kv(a.merge_set)}
    if a.merge_set:
        print(f"merge: {mcfg}")
    team_tl = ({**kv(a.team_set), **({"feat": a.team_feat} if a.team_feat else {})} if a.team_tracklet else None)
    opts = {"split": a.split, "out": str(a.out), "retrack": a.retrack, "merge": a.merge, "merge_cfg": mcfg,
            "keep_unmerged": a.keep_unmerged, "max_gap": a.max_gap, "smooth": a.smooth, "min_len": a.min_len,
            "post_extra": kv(a.post_set), "team_tl": team_tl, "merge_feat": a.merge_feat}
    dirs = seq_dirs([a.seqs])
    (a.out / "seqs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run_seq, [(str(d), opts, cfg, names) for d in dirs]))
    runs = list(dict.fromkeys(res[0]))
    print(f"track + nối + hậu xử lý: {len(runs)} biến thể, {time.time() - t0:.0f} s")

    # chấm: evaluate_variant đọc <pred_root>/SoccerNetGS-<split>/<tên>/<seq>.json
    seqs = [d.name for d in dirs]
    with ProcessPoolExecutor(a.jobs) as ex:
        jobs = [(a.data, a.out / "predictions", a.split, [r], seqs, v) for v in a.variants for r in runs]
        ev = list(ex.map(evaluate_variant, *zip(*jobs, strict=True)))
    rows = pd.DataFrame([r for lst in ev for r in lst])
    ps = a.out / "results" / f"per_seq_{a.split}.csv"
    ps.parent.mkdir(parents=True, exist_ok=True)
    new = rows[rows.seq != "COMBINED"]
    if ps.exists():
        old = pd.read_csv(ps)
        old = old[~(old.tracker.isin(new.tracker) & old.variant.isin(new.variant))]
        new = pd.concat([old, new])
    new.to_csv(ps, index=False)
    rows = rows[rows.seq == "COMBINED"]
    summ = rows[rows.variant == a.variants[0]].drop(columns=["seq", "variant"]).set_index("tracker")
    for v in a.variants[1:]:
        summ[f"HOTA_{v}"] = rows[rows.variant == v].set_index("tracker").HOTA
    if not a.no_heatmap:
        with ProcessPoolExecutor(a.jobs) as ex:
            hr = list(ex.map(_heat_seq, [(str(a.data / a.split / s), str(a.out), runs) for s in seqs]))
        h = pd.DataFrame([r for lst in hr for r in lst]).groupby("tracker")[COLS[7:]].mean()
        summ = summ.join(h)
    summ = summ[[c for c in COLS if c in summ] + [f"HOTA_{v}" for v in a.variants[1:]]]
    print(f"xong sau {time.time() - t0:.0f} s\n")
    res_dir = a.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    allp = res_dir / f"quick_{a.split}.csv"
    old = pd.read_csv(allp, index_col="tracker") if allp.exists() else None
    merged = summ if old is None else pd.concat([old.drop(index=summ.index, errors="ignore"), summ])
    merged.round(4).to_csv(allp)
    show = summ.copy()
    for c in ["HOTA", "AssA", "DetA", "IDF1", "MOTA"] + [f"HOTA_{v}" for v in a.variants[1:]]:
        show[c] = show[c].round(1)
    for c in COLS[7:]:
        if c in show:
            show[c] = show[c].round(3)
    show = show.sort_values("HOTA", ascending=False)
    try:
        print(show.to_markdown())
    except ImportError:                                  # thiếu tabulate
        print(show.to_string())
    print(f"\n-> {allp}")


def _heat_seq(job):
    seq, out, runs = Path(job[0]), Path(job[1]), job[2]
    gt = hm.load_gt(seq)
    return [{"tracker": r, "seq": seq.name,
             **hm.eval_seq(gt, pd.read_csv(out / "tracks" / r / seq.name / "tracks.csv"))} for r in runs]


if __name__ == "__main__":
    main()
