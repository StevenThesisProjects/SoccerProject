"""Team classifier trên sequence SoccerNet-GSR + tích hợp vào tracker (Task 4.4) - mọi thứ ra `outputs/team_test/`.

    # 1) tạo sequence + đội dự đoán (det_team.npy) vào outputs/team_test/seqs/<split>/<seq>
    python -m soccer_tracking.team.gsr prepare --data data/SoccerNetGS --split test --max-seqs 3
    # 2) so sánh tracker KHÔNG đội / chỉ trọng tài / đội dự đoán / vote offline / đội thật (oracle) -> HOTA, IDF1, IDSW
    python -m soccer_tracking.team.gsr ablate --split test --tracker D_pitch_team_oc
    # 3) video khung màu theo đội
    python -m soccer_tracking.team.gsr render --data data/SoccerNetGS --split test --seq SNGS-116 --variant file

    # 4) đủ 49 video test với H tự động `kp` (track_work/9_team_kp49.ps1): không đội / đội dự đoán / đội nhãn
    python -m soccer_tracking.team.gsr prepare --h-mode kp --jobs 4 --skip-existing --out outputs/team_test_kp
    python -m soccer_tracking.team.gsr ablate --variants no_team predicted oracle --data data/SoccerNetGS \\
        --out outputs/team_test_kp

`prepare` dùng bbox GT + class thật (role) làm "detector" để cô lập lỗi của team classifier. Cấu hình lấy từ
outputs/team_test/eval/best_config.json (chọn trên valid) hoặc --config.
`--h-mode kp`: dùng lại H_per_frame.npy đã có trong --h-from (NBJW + GMC, không dùng nhãn), không tính lại H.
`ablate --data`: chấm thêm HOTA trên sân (pitch_loc) và trên ảnh, gộp mọi video, giống Bảng 2.2 của báo cáo.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..gsr.format import frame_images, gt_detections, image_paths, load_labels, objects_df
from . import DEFAULT_OUT
from . import features as ft
from .classifier import TeamClassifier, TeamConfig

DEFAULT_CFG = Path(DEFAULT_OUT) / "eval" / "best_config.json"
DONE = "team_prepare.json"                     # có file này = `prepare` đã xong video đó
DEFAULT_KP = Path("outputs/soccernet_test/kp_test/seqs")
VARIANT_NAMES = ["no_team", "referee_only", "predicted", "oracle"]


def load_config(path: Path | None) -> TeamConfig:
    p = Path(path) if path else DEFAULT_CFG
    if not p.exists():
        return TeamConfig(feature="hsv_hist", method="kmeans", region="torso", margin=0.10, gk="unknown")
    d = json.loads(p.read_text(encoding="utf-8"))
    d.pop("name", None)
    return TeamConfig(**d)


def classify_dets(frames, dets_by_frame: dict, cfg: TeamConfig, fit_stride: int = 5, n: int | None = None):
    """frames: iterator ảnh BGR theo thứ tự frame. -> (teams_by_frame, classifier, F_by_frame).

    Học K-means trên các frame cách `fit_stride` (không dùng nhãn), rồi dự đoán mọi detection."""
    region = ft.REGIONS[cfg.region]
    n = len(dets_by_frame) if n is None else n
    feats: dict[int, np.ndarray] = {}
    for f, img in zip(range(n), frames, strict=False):
        lst = dets_by_frame.get(f, [])
        feats[f] = ft.frame_stats(img, [d.bbox for d in lst], region)
    fit_F = [feats[f] for f in sorted(feats) if f % fit_stride == 0 and len(feats[f])]
    fit_c = [np.array([d.class_id for d in dets_by_frame[f]]) for f in sorted(feats) if f % fit_stride == 0
             and len(feats[f])]
    clf = TeamClassifier(cfg).fit(np.concatenate(fit_F), np.concatenate(fit_c))
    teams = {}
    for f in range(n):
        lst = dets_by_frame.get(f, [])
        if len(lst):
            teams[f] = clf.predict_features(feats[f], np.array([d.class_id for d in lst])).astype(int).tolist()
        else:
            teams[f] = []
    return teams, clf, feats


def _rows(teams_by_frame: dict, dets_by_frame: dict) -> np.ndarray:
    return np.array([teams_by_frame[f][i] for f in sorted(dets_by_frame)
                     for i in range(len(dets_by_frame[f]))], np.int8)


def reuse_h(out_dir: Path, kp_seq: Path, obj: pd.DataFrame) -> dict:
    """Chép H đã tính sẵn (vd kp = NBJW + GMC) vào seq vừa tạo, đo lại lỗi H so với nhãn. -> cột thống kê H."""
    from ..gsr.prepare import h_quality
    info_p = out_dir / "seqinfo.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    H = np.load(kp_seq / "H_per_frame.npy")
    if H.shape != (info["n_frames"], 3, 3):
        raise ValueError(f"{kp_seq}: H {H.shape} không khớp {info['n_frames']} frame")
    np.save(out_dir / "H_per_frame.npy", H)
    q = h_quality(H, obj)
    q.to_csv(out_dir / "H_quality.csv", index=False)
    src = {"h_mode": "kp", "h_from": kp_seq.as_posix()}
    (out_dir / "H_info.json").write_text(json.dumps(src, indent=1), encoding="utf-8")
    info_p.write_text(json.dumps({**info, **src}, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = q[q.has_H.astype(bool)] if len(q) else q
    return {"H_coverage": len(ok) / max(len(q), 1), "H_median_m": float(ok.median_m.median()) if len(ok) else np.nan,
            "H_p95_m": float(ok.p95_m.median()) if len(ok) else np.nan}


def prepare_team_seq(seq_dir: Path, out_dir: Path, split: str, cfg: TeamConfig, h_mode: str = "gt",
                     fit_stride: int = 5, h_from: Path | None = None) -> dict:
    """Tạo seq chuẩn (bbox GT + H) rồi thêm det_team.npy (đội dự đoán) và det_team_oracle.npy (đội thật)."""
    from ..gsr.prepare import prepare_sequence
    data = load_labels(seq_dir / "Labels-GameState.json")
    r = prepare_sequence(seq_dir, out_dir, split, "gt", "none" if h_mode == "kp" else h_mode)
    if h_mode == "kp":
        r.update(reuse_h(out_dir, Path(h_from or DEFAULT_KP / split) / seq_dir.name, objects_df(data)))
    images = frame_images(data)
    paths = image_paths(seq_dir, images, data)
    size = (int(images[0].get("width", 1920)), int(images[0].get("height", 1080)))
    gt_team: dict = {}
    dets = gt_detections(objects_df(data), len(images), size, gt_team)
    teams, clf, _ = classify_dets((cv2.imread(str(p)) for p in paths), dets, cfg, fit_stride, len(images))
    np.save(out_dir / "det_team.npy", _rows(teams, dets))
    np.save(out_dir / "det_team_oracle.npy", _rows(gt_team, dets))
    (out_dir / "team_classifier.json").write_text(clf.to_json(), encoding="utf-8")
    pred, gt = _rows(teams, dets), _rows(gt_team, dets)
    cls = np.array([d.class_id for f in sorted(dets) for d in dets[f]])
    m = (cls == 2) & np.isin(gt, [0, 1]) & np.isin(pred, [0, 1])
    acc = max(((pred == gt) & m).sum(), ((pred == 1 - gt) & m).sum()) / max(m.sum(), 1)
    return {**r, "team_acc_known": float(acc), "team_known_ratio": float(np.isin(pred[cls == 2], [0, 1]).mean())}


def _swap_if_needed(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    m = np.isin(pred, [0, 1]) & np.isin(gt, [0, 1])
    if ((pred == 1 - gt) & m).sum() > ((pred == gt) & m).sum():
        out = pred.copy()
        out[pred == 0], out[pred == 1] = 1, 0
        return out
    return pred


def team_variants(seq_dir: Path, inp: dict) -> dict[str, dict]:
    """Các nguồn đội cho tracker -> {tên: (team_source, team_by_frame)}."""
    from ..datasets.seq import _rows_order
    pred_arr = np.load(seq_dir / "det_team.npy")
    gt_arr = np.load(seq_dir / "det_team_oracle.npy")
    order = _rows_order(inp["dets"])

    def to_dict(arr):
        out = {f: [-1] * len(v) for f, v in inp["dets"].items()}
        for row, (f, i) in enumerate(order):
            out[f][i] = int(arr[row])
        return out
    return {"no_team": ("none", None), "referee_only": ("class", None), "predicted": ("file", to_dict(pred_arr)),
            "oracle": ("file", to_dict(gt_arr))}


def _prepare_job(job) -> dict:
    seq_dir, out_dir, split, cfg, h_mode, stride, h_from = job
    r = prepare_team_seq(seq_dir, out_dir, split, cfg, h_mode, stride, h_from)
    (out_dir / DONE).write_text(json.dumps(r, default=float), encoding="utf-8")      # ghi cuối cùng = seq đã xong
    return r


def _pool_map(fn, jobs: list, n_jobs: int):
    """Trả kết quả lần lượt khi xong; n_jobs = 1 chạy thẳng trong tiến trình này."""
    if n_jobs <= 1:
        yield from map(fn, jobs)
        return
    with ProcessPoolExecutor(n_jobs) as ex:
        yield from ex.map(fn, jobs)


def cmd_prepare(a):
    from tqdm import tqdm
    cfg = load_config(a.config)
    seqs = sorted(Path(a.data, a.split).glob("SNGS-*"))
    if a.seqs:
        seqs = [s for s in seqs if s.name in a.seqs]
    if a.max_seqs:
        seqs = seqs[:a.max_seqs]
    h_from = Path(a.h_from or DEFAULT_KP / a.split) if a.h_mode == "kp" else None
    if h_from:
        miss = [s.name for s in seqs if not (h_from / s.name / "H_per_frame.npy").exists()]
        if miss:
            raise FileNotFoundError(f"thiếu H trong {h_from}: {miss}")
    sdir = Path(a.out) / "seqs" / a.split
    done = [s for s in seqs if a.skip_existing and (sdir / s.name / DONE).exists()]
    rows = [json.loads((sdir / s.name / DONE).read_text(encoding="utf-8")) for s in done]
    if done:
        print(f"bỏ qua {len(done)} video đã xong")
    jobs = [(s, sdir / s.name, a.split, cfg, a.h_mode, a.fit_stride, h_from) for s in seqs if s not in done]
    for r in tqdm(_pool_map(_prepare_job, jobs, a.jobs), total=len(jobs), desc="team prepare", unit="seq"):
        rows.append(r)
        tqdm.write(f"  {r['seq']}: đội đúng (đã gán) {r['team_acc_known']:.1%}, đã gán {r['team_known_ratio']:.1%}")
    rows.sort(key=lambda r: r["seq"])
    out = Path(a.out) / "results"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"team_prepare_{a.split}.csv", index=False)


def _ablate_job(job) -> list[dict]:
    """Một video: chạy mọi (tracker, nguồn đội), ghi tracks.csv (+ predictions JSON nếu cần chấm trên sân)."""
    from ..gsr.format import tracks_to_predictions, write_predictions
    from ..gsr.track import class_names
    from ..io import save_tracks_csv
    from ..tracking.registry import load_tracker_config, resolve
    from ..tracking.run import load_seq_inputs, run_one
    d, trackers, names, out, split, write_preds = job
    cfg = load_tracker_config(None)
    common = {**cfg.get("common", {}), "classes": ["player", "goalkeeper", "referee", "other"]}
    base = load_seq_inputs(d, "dynamic")
    variants = {k: v for k, v in team_variants(d, base).items() if k in names}
    sn = json.loads((d / "sn_frames.json").read_text(encoding="utf-8")) if write_preds else None
    rows = []
    for tname in trackers:
        spec = resolve(cfg, tname)
        for vname, (src, tb) in variants.items():
            inp = {**base, "team": tb}
            try:
                df, info = run_one(inp, tname, spec, common, src)
            except ImportError as e:
                print(f"⚠️  {e}")
                continue
            m = info.get("metrics", {})
            save_tracks_csv(df, out / "tracks" / vname / tname / d.name / "tracks.csv")
            if write_preds:
                preds = tracks_to_predictions(df, base["H"], sn["image_ids"], sn["video_id"], class_names(base["dets"]))
                write_predictions(preds, out / "predictions" / f"SoccerNetGS-{split}" / f"{tname}@{vname}"
                                  / f"{d.name}.json")
            if vname == "predicted":                       # vote offline theo track
                from .smooth import smooth_tracks_df
                sm = smooth_tracks_df(df.rename(columns={"team_id": "team", "track_id": "id"}))
                sm = sm.rename(columns={"team": "team_id", "id": "track_id"})
                save_tracks_csv(sm, out / "tracks" / "predicted_vote" / tname / d.name / "tracks.csv")
            rows.append({"seq": d.name, "tracker": tname, "team_source": vname, **{k: m.get(k) for k in
                         ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "IDs")}, **info["proxy"]})
    return rows


def _score_job(job) -> list[dict]:
    from ..gsr.evaluate import evaluate_variant
    data, out, split, run, seqs, space = job
    return evaluate_variant(data, out / "predictions", split, [run], seqs, space)


def score_combined(data: Path, out: Path, split: str, runs: list[tuple[str, str]], seqs: list[str],
                   n_jobs: int = 1) -> pd.DataFrame:
    """Chấm bằng sn-trackeval trên sân + trên ảnh. -> bảng dài, seq = 'COMBINED' là gộp mọi video."""
    jobs = [(data, out, split, f"{t}@{v}", seqs, sp) for sp in ("pitch_loc", "image") for t, v in runs]
    df = pd.DataFrame([r for rows in _pool_map(_score_job, jobs, n_jobs) for r in rows])
    df[["tracker", "team_source"]] = df.tracker.str.split("@", n=1, expand=True)
    return df


def ablation_markdown(sc: pd.DataFrame, split: str, n_seq: int, h_modes: list[str]) -> str:
    md = [f"# Ảnh hưởng của đội lên tracking – SoccerNet-GSR `{split}`, {n_seq} video", "",
          f"bbox nhãn, H `{'/'.join(h_modes)}`, chưa nối ReID. Gộp mọi video (COMBINED), sn-trackeval; "
          "IDSW là tổng, cột cuối là trung bình mỗi video.", ""]
    keys = ["HOTA", "DetA", "AssA", "IDF1", "IDSW"]
    title = {"pitch_loc": "Trên sân (pitch_loc, dung sai 5 m)", "image": "Trên ảnh (IoU bbox)"}
    for sp, g in sc[sc.seq == "COMBINED"].groupby("variant", sort=False):
        md += [f"## {title[sp]}", "", "| Tracker | Nguồn đội | " + " | ".join(keys) + " | IDSW / video |",
               "|---" * (len(keys) + 3) + "|"]
        for r in g.itertuples(index=False):
            md.append(f"| {r.tracker} | {r.team_source} | " + " | ".join(f"{getattr(r, k):.1f}" for k in keys[:-1])
                      + f" | {r.IDSW:.0f} | {r.IDSW / n_seq:.1f} |")
        md.append("")
    return "\n".join(md)


def cmd_ablate(a):
    from tqdm import tqdm
    out = Path(a.out)
    seqs = sorted(p for p in (out / "seqs" / a.split).glob("SNGS-*") if (p / "det_team_oracle.npy").exists())
    if not seqs:
        raise FileNotFoundError(f"chưa có video nào trong {out / 'seqs' / a.split} - chạy `prepare` trước")
    if a.expect and len(seqs) != a.expect:
        raise RuntimeError(f"có {len(seqs)} video, cần {a.expect} - chạy lại `prepare --skip-existing`")
    jobs = [(d, a.tracker, a.variants, out, a.split, bool(a.data)) for d in seqs]
    rows = [r for rs in tqdm(_pool_map(_ablate_job, jobs, a.jobs), total=len(jobs), desc="ablate", unit="seq")
            for r in rs]
    res = pd.DataFrame(rows)
    rdir = out / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    res.to_csv(rdir / f"team_ablation_{a.split}.csv", index=False)
    cols = [c for c in ("HOTA", "AssA", "IDF1", "IDSW", "n_ids") if c in res.columns]
    text = res.groupby(["tracker", "team_source"], sort=False)[cols].mean().round(2).to_string()
    if a.data:
        runs = list(dict.fromkeys(zip(res.tracker, res.team_source, strict=True)))
        sc = score_combined(Path(a.data), out, a.split, runs, [d.name for d in seqs], a.jobs)
        sc.to_csv(rdir / f"team_ablation_{a.split}_scores.csv", index=False)
        h_modes = sorted({json.loads((d / "seqinfo.json").read_text(encoding="utf-8"))["h_mode"] for d in seqs})
        text = (ablation_markdown(sc, a.split, len(seqs), h_modes)
                + f"\n## Trung bình {len(seqs)} video, chấm trên ảnh (cách tính của Bảng 5.2 cũ)\n\n```\n{text}\n```\n")
    print(text)
    (rdir / f"team_ablation_{a.split}.md").write_text(text, encoding="utf-8")


def cmd_render(a):
    out = Path(a.out)
    for s in a.seq:
        raw = Path(a.data, a.split, s)
        data = load_labels(raw / "Labels-GameState.json")
        images = frame_images(data)
        paths = image_paths(raw, images, data)
        fps = float(data.get("info", {}).get("frame_rate", 25) or 25)
        for var in a.variant:
            for tr in a.tracker:
                csv = out / "tracks" / var / tr / s / "tracks.csv"
                if not csv.exists():
                    print(f"thiếu {csv} - chạy `ablate` trước")
                    continue
                from .render import image_frames, render_video
                n = len(paths) if a.max_frames is None else min(len(paths), a.max_frames)
                mp4 = render_video(image_frames(paths), n, fps, pd.read_csv(csv),
                                   out / "videos" / var / tr / f"{s}.mp4", f"{tr} | team={var}")
                print("->", mp4)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Team classifier + tracker trên SoccerNet-GSR")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", default="data/SoccerNetGS")
    p.add_argument("--split", default="test")
    p.add_argument("--seqs", nargs="*", default=None)
    p.add_argument("--max-seqs", type=int, default=None)
    p.add_argument("--h-mode", default="gt", choices=["gt", "gmc", "kp", "none"],
                   help="kp: dùng lại H có sẵn trong --h-from (NBJW + GMC, không dùng nhãn)")
    p.add_argument("--h-from", type=Path, default=None,
                   help=f"thư mục chứa <seq>/H_per_frame.npy (mặc định {DEFAULT_KP}/<split>)")
    p.add_argument("--jobs", type=int, default=1, help="số video chạy song song")
    p.add_argument("--skip-existing", action="store_true", help="bỏ qua video đã xong (chạy tiếp khi bị ngắt)")
    p.add_argument("--fit-stride", type=int, default=5)
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=DEFAULT_OUT)
    p = sub.add_parser("ablate")
    p.add_argument("--split", default="test")
    p.add_argument("--tracker", nargs="+", default=["D_pitch_team_oc"])
    p.add_argument("--variants", nargs="+", default=VARIANT_NAMES, choices=VARIANT_NAMES, help="nguồn đội cần so")
    p.add_argument("--data", type=Path, default=None,
                   help="thư mục SoccerNetGS gốc -> chấm thêm trên sân, gộp mọi video")
    p.add_argument("--expect", type=int, default=None, help="báo lỗi nếu số video khác số này")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default=DEFAULT_OUT)
    p = sub.add_parser("render")
    p.add_argument("--data", default="data/SoccerNetGS")
    p.add_argument("--split", default="test")
    p.add_argument("--seq", nargs="+", required=True)
    p.add_argument("--tracker", nargs="+", default=["D_pitch_team_oc"])
    p.add_argument("--variant", nargs="+", default=["predicted"],
                   choices=["no_team", "referee_only", "predicted", "predicted_vote", "oracle"])
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "ablate": cmd_ablate, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
