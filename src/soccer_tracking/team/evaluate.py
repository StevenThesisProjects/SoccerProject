"""Đánh giá team classifier bằng nhãn `team` (left/right) + `role` của SoccerNet-GSR (Task 4.5).

Nhãn thật: mỗi người trong GT có attributes.team ∈ {left, right} (thủ môn cũng có), trọng tài không có đội.
Phân cụm không giám sát không biết cụm nào là left/right -> mỗi clip chọn hoán vị (2!) tốt nhất khi chấm.
Chọn cấu hình trên `valid`, báo cáo trên `test` (không chỉnh theo test).

    python -m soccer_tracking.team.evaluate extract --data data/SoccerNetGS --split valid --stride 10
    python -m soccer_tracking.team.evaluate sweep   --split valid
    python -m soccer_tracking.team.evaluate report  --split test --config outputs/team_test/eval/best_config.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..gsr.format import frame_images, image_paths, is_labeled, load_labels, objects_df
from ..types import TEAM_REFEREE, TEAM_UNKNOWN
from . import DEFAULT_OUT
from . import features as ft
from .classifier import CLS_GK, CLS_PLAYER, CLS_REF, TeamClassifier, TeamConfig
from .smooth import switches_per_track, vote_by_track

ROLE_CLS = {"goalkeeper": CLS_GK, "player": CLS_PLAYER, "referee": CLS_REF}
TEAM_ID = {"left": 0, "right": 1}
REGION_NAMES = ["torso", "third", "torso_wide"]


# ───────────────────────── 1. trích đặc trưng (cache) ─────────────────────────
def extract_seq(args) -> str:
    seq_dir, out_npz, stride, save_crops = args
    seq_dir, out_npz = Path(seq_dir), Path(out_npz)
    data = load_labels(seq_dir / "Labels-GameState.json")
    images = frame_images(data)
    paths = image_paths(seq_dir, images, data)
    obj = objects_df(data)
    obj = obj[obj.role.isin(ROLE_CLS)]
    keep_f = [f for f in range(0, len(images), stride) if is_labeled(images[f])]
    rec = {"frame": [], "track": [], "cls": [], "team": [], "bbox": [], "F": {r: [] for r in REGION_NAMES}}
    crops = []
    for f in keep_f:
        g = obj[obj.frame_id == f]
        if g.empty:
            continue
        img = cv2.imread(str(paths[f]))
        if img is None:
            continue
        H, W = img.shape[:2]
        for r in g.itertuples(index=False):
            b = (max(0.0, r.x1), max(0.0, r.y1), min(float(W), r.x2), min(float(H), r.y2))
            if b[2] - b[0] < 8 or b[3] - b[1] < 16:
                continue
            rec["frame"].append(f)
            rec["track"].append(int(r.track_id))
            rec["cls"].append(ROLE_CLS[r.role])
            rec["team"].append(TEAM_ID.get(r.team, TEAM_REFEREE if r.role == "referee" else TEAM_UNKNOWN))
            rec["bbox"].append(b)
            for nm in REGION_NAMES:
                rec["F"][nm].append(ft.crop_stats(img, b, ft.REGIONS[nm]))
            if save_crops:
                x1, y1, x2, y2 = map(int, b)
                crops.append(cv2.resize(img[y1:y2, x1:x2], (48, 96)))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, frame=np.array(rec["frame"]), track=np.array(rec["track"]), cls=np.array(rec["cls"]),
                        team=np.array(rec["team"]), bbox=np.array(rec["bbox"], np.float32),
                        **{f"F_{k}": np.array(v, np.float32) for k, v in rec["F"].items()},
                        **({"crops": np.array(crops, np.uint8)} if save_crops else {}))
    return seq_dir.name


def cmd_extract(a):
    seqs = sorted(Path(a.data, a.split).glob("SNGS-*"))
    if a.max_seqs:
        seqs = seqs[:a.max_seqs]
    cdir = Path(a.out) / "cache" / a.split
    jobs = [(s, cdir / f"{s.name}.npz", a.stride, True) for s in seqs
            if a.force or not (cdir / f"{s.name}.npz").exists()]
    print(f"{len(seqs)} sequence, cần trích {len(jobs)}")
    with Pool(a.workers) as p:
        for i, n in enumerate(p.imap_unordered(extract_seq, jobs), 1):
            print(f"  [{i}/{len(jobs)}] {n}", flush=True)


# ───────────────────────── 2. chấm điểm ─────────────────────────
def load_cache(out: Path, split: str) -> dict[str, dict]:
    res = {}
    for p in sorted((Path(out) / "cache" / split).glob("*.npz")):
        z = np.load(p)
        res[p.stem] = {k: z[k] for k in z.files}
    return res


def best_perm(pred: np.ndarray, gt: np.ndarray) -> tuple[bool, int]:
    """Hoán vị (giữ/đổi 0<->1) khớp nhiều nhất trên người có đội thật và có dự đoán 0/1. -> (swap, n_match)."""
    m = np.isin(gt, [0, 1]) & np.isin(pred, [0, 1])
    keep = int(((pred == gt) & m).sum())
    swap = int(((pred == 1 - gt) & m).sum())
    return swap > keep, max(keep, swap)


def apply_perm(pred: np.ndarray, swap: bool) -> np.ndarray:
    if not swap:
        return pred
    out = pred.copy()
    out[pred == 0], out[pred == 1] = 1, 0
    return out


def eval_seq(d: dict, cfg: TeamConfig, smooth: bool = False, fit_frac: float = 1.0) -> dict:
    F = d[f"F_{cfg.region}"]
    cls, gt = d["cls"], d["team"]
    fit_mask = d["frame"] <= np.quantile(d["frame"], fit_frac) if fit_frac < 1 else np.ones(len(F), bool)
    clf = TeamClassifier(cfg).fit(F[fit_mask], cls[fit_mask])
    pred = clf.predict_features(F, cls)
    if smooth:
        pred = vote_by_track(d["track"], pred)
    # GK: bỏ khỏi hoán vị (chọn hoán vị chỉ bằng cầu thủ để GK đánh giá độc lập)
    swap, _ = best_perm(pred[cls == CLS_PLAYER], gt[cls == CLS_PLAYER])
    pred = apply_perm(pred, swap)
    return {"pred": pred, "gt": gt, "cls": cls, "info": clf.fit_info_, "swap": swap, "clf": clf}


def summarize(res: dict) -> dict:
    pred, gt, cls = res["pred"], res["gt"], res["cls"]
    out = dict(res["info"])
    p = cls == CLS_PLAYER
    k = p & np.isin(pred, [0, 1])
    out["n_players"] = int(p.sum())
    out["acc_all"] = float(((pred == gt) & p).sum() / max(p.sum(), 1))               # không xác định tính là sai
    out["acc_known"] = float(((pred == gt) & k).sum() / max(k.sum(), 1))             # chỉ trên cái đã gán
    out["coverage"] = float(k.sum() / max(p.sum(), 1))
    g = cls == CLS_GK
    gk = g & np.isin(pred, [0, 1])
    out["n_gk"] = int(g.sum())
    out["gk_unknown"] = float(1 - gk.sum() / max(g.sum(), 1)) if g.sum() else np.nan
    out["gk_acc_known"] = float(((pred == gt) & gk).sum() / max(gk.sum(), 1)) if gk.sum() else np.nan
    r = cls == CLS_REF
    out["ref_recall"] = float((pred[r] == TEAM_REFEREE).mean()) if r.sum() else np.nan
    nonref = ~r
    out["ref_false_pos"] = float((pred[nonref] == TEAM_REFEREE).mean())              # người khác bị gọi là trọng tài
    return out


def run_config(cache: dict, cfg: TeamConfig, smooth: bool = False, fit_frac: float = 1.0):
    rows, results = [], {}
    for name, d in cache.items():
        if (d["cls"] == CLS_PLAYER).sum() < 20:
            continue
        try:
            res = eval_seq(d, cfg, smooth, fit_frac)
        except ValueError:
            continue
        results[name] = res
        rows.append({"seq": name, **summarize(res)})
    return pd.DataFrame(rows), results


def confusion(results: dict) -> pd.DataFrame:
    """Hàng: nhãn thật {đội A, đội B, GK-A, GK-B, trọng tài}; cột: dự đoán {0, 1, trọng tài, không xác định}."""
    rows = ["player_0", "player_1", "gk_0", "gk_1", "referee"]
    cols = ["pred_0", "pred_1", "pred_referee", "pred_unknown"]
    M = pd.DataFrame(0, index=rows, columns=cols)
    cmap = {0: "pred_0", 1: "pred_1", TEAM_REFEREE: "pred_referee", TEAM_UNKNOWN: "pred_unknown"}
    for res in results.values():
        for p, g, c in zip(res["pred"], res["gt"], res["cls"], strict=True):
            if c == CLS_REF:
                r = "referee"
            elif c == CLS_GK and g in (0, 1):
                r = f"gk_{g}"
            elif c == CLS_PLAYER and g in (0, 1):
                r = f"player_{g}"
            else:
                continue
            M.loc[r, cmap[int(p)]] += 1
    return M


# ───────────────────────── 3. quét cấu hình ─────────────────────────
def descriptor_grid() -> list[tuple[str, TeamConfig]]:
    out = []
    for f, m, r in itertools.product(["hsv_hist", "hsv_mean", "lab_mean", "lab_hist"], ["kmeans", "gmm"], REGION_NAMES):
        n_pca = 8 if f.endswith("_hist") else 0
        out.append((f"{f}|{m}|{r}|pca{n_pca}", TeamConfig(feature=f, method=m, region=r, n_pca=n_pca, margin=0.0)))
    for f in ("hsv_hist", "lab_hist"):
        out.append((f"{f}|kmeans|torso|pca0",
                    TeamConfig(feature=f, method="kmeans", region="torso", n_pca=0, margin=0.0)))
    return out


def cmd_sweep(a):
    cache = load_cache(Path(a.out), a.split)
    ev = Path(a.out) / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg in descriptor_grid():
        df, _ = run_config(cache, cfg)
        rows.append({"config": name, "acc_all": df.acc_all.mean(), "acc_median": df.acc_all.median(),
                     "acc_p10": df.acc_all.quantile(0.1), "min": df.acc_all.min(), "n_seq": len(df)})
        r = rows[-1]
        print(f"{name:34s} acc={r['acc_all']:.3f} median={r['acc_median']:.3f} p10={r['acc_p10']:.3f}", flush=True)
    sw = pd.DataFrame(rows).sort_values("acc_all", ascending=False)
    sw.to_csv(ev / f"sweep_descriptor_{a.split}.csv", index=False)
    best_name = sw.iloc[0].config
    best = dict(descriptor_grid())[best_name]
    print("tốt nhất:", best_name)
    # vòng 2: unknown margin, trim, GK, extra cluster, referee cluster, fit sớm
    base = best
    var = {"margin0": base, "margin0.05": replace(base, margin=0.05), "margin0.10": replace(base, margin=0.10),
           "margin0.20": replace(base, margin=0.20), "trim0.10": replace(base, trim=0.10),
           "trim0.10+margin0.10": replace(base, trim=0.10, margin=0.10), "gk_unknown": replace(base, gk="unknown"),
           "gk_radius1.5": replace(base, gk_radius=1.5), "gk_radius3": replace(base, gk_radius=3.0),
           "extra1_refcluster": replace(base, extra_clusters=1, ref_mode="cluster"),
           "extra2_refcluster": replace(base, extra_clusters=2, ref_mode="cluster")}
    rows = []
    for name, cfg in var.items():
        for smooth in (False, True):
            df, _ = run_config(cache, cfg, smooth)
            rows.append({"variant": name, "smooth": smooth, "acc_all": df.acc_all.mean(),
                         "acc_known": df.acc_known.mean(), "coverage": df.coverage.mean(),
                         "gk_unknown": df.gk_unknown.mean(),
                         "gk_acc_known": df.gk_acc_known.mean(), "ref_recall": df.ref_recall.mean(),
                         "ref_false_pos": df.ref_false_pos.mean()})
    for fr in (0.1, 0.25, 0.5):
        df, _ = run_config(cache, base, False, fit_frac=fr)
        rows.append({"variant": f"fit_first_{int(fr * 100)}%", "smooth": False, "acc_all": df.acc_all.mean(),
                     "acc_known": df.acc_known.mean(), "coverage": df.coverage.mean(),
                     "gk_unknown": df.gk_unknown.mean(),
                     "gk_acc_known": df.gk_acc_known.mean(), "ref_recall": df.ref_recall.mean(),
                     "ref_false_pos": df.ref_false_pos.mean()})
    v2 = pd.DataFrame(rows)
    v2.to_csv(ev / f"sweep_variants_{a.split}.csv", index=False)
    print(v2.round(3).to_string(index=False))
    (ev / "best_descriptor.json").write_text(json.dumps({"name": best_name, **asdict(best)}, indent=2),
                                             encoding="utf-8")


# ───────────────────────── 4. báo cáo, confusion matrix, phân tích lỗi ─────────────────────────
def contact_sheet(crops: np.ndarray, labels: list[str], cols: int = 16, scale: int = 1) -> np.ndarray:
    n = len(crops)
    rows = (n + cols - 1) // cols
    h, w = crops.shape[1] * scale, crops.shape[2] * scale
    sheet = np.full((rows * (h + 14), cols * w, 3), 255, np.uint8)
    for i, (c, t) in enumerate(zip(crops, labels, strict=True)):
        r, k = divmod(i, cols)
        if scale != 1:
            c = cv2.resize(c, (w, h))
        sheet[r * (h + 14) + 14:(r + 1) * (h + 14), k * w:(k + 1) * w] = c
        cv2.putText(sheet, t, (k * w + 1, r * (h + 14) + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet


def plot_confusion(M: pd.DataFrame, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = M.to_numpy().astype(float)
    P = A / np.maximum(A.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=20)
    ax.set_yticks(range(M.shape[0]), M.index)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{int(A[i, j])}\n{P[i, j]:.0%}", ha="center", va="center",
                    color="white" if P[i, j] > 0.55 else "black", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_report(a):
    out = Path(a.out)
    ev = out / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    cfgd = json.loads(Path(a.config or ev / "best_descriptor.json").read_text(encoding="utf-8"))
    cfgd.pop("name", None)
    cfg = TeamConfig(**cfgd)
    if a.margin is not None:
        cfg = replace(cfg, margin=a.margin)
    cache = load_cache(out, a.split)
    tag = a.split
    rows = {}
    for smooth in (False, True):
        df, res = run_config(cache, cfg, smooth)
        rows[smooth] = (df, res)
        df.to_csv(ev / f"per_seq_{tag}{'_smooth' if smooth else ''}.csv", index=False)
        M = confusion(res)
        M.to_csv(ev / f"confusion_{tag}{'_smooth' if smooth else ''}.csv")
        plot_confusion(M, ev / f"confusion_{tag}{'_smooth' if smooth else ''}.png",
                       f"{tag}: {cfg.feature}/{cfg.method}/{cfg.region}{' + vote theo track' if smooth else ''}")
    df, res = rows[False]
    # chuyển động đổi đội trong track (dự đoán theo frame, chưa smooth) -> chỉ số "không đổi đội giữa chừng"
    sw = []
    for name, r in res.items():
        d = cache[name]
        s = switches_per_track(d["track"], d["frame"], r["pred"])
        s["seq"] = name
        sw.append(s)
    sw = pd.concat(sw)
    sw.to_csv(ev / f"switches_{tag}.csv", index=False)
    summary = {"split": tag, "n_seq": len(df), "config": asdict(cfg),
               "n_players": int(df.n_players.sum()),
               "acc_players_macro": df.acc_all.mean(),
               "acc_players_micro": float((df.acc_all * df.n_players).sum() / df.n_players.sum()),
               "acc_known": df.acc_known.mean(), "coverage": df.coverage.mean(),
               "acc_players_smoothed": rows[True][0].acc_all.mean(), "gk_unknown": df.gk_unknown.mean(),
               "gk_acc_known": df.gk_acc_known.mean(), "ref_recall": df.ref_recall.mean(),
               "ref_false_pos": df.ref_false_pos.mean(),
               "tracks_with_switch_raw": float((sw.switches > 0).mean()),
               "seq_acc_lt_90": int((df.acc_all < 0.9).sum()),
               "seq_acc_lt_70": int((df.acc_all < 0.7).sum()), "seq_acc_median": df.acc_all.median(),
               "corr_separation_acc": float(np.corrcoef(df.separation, df.acc_all)[0, 1])}
    (ev / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))

    # ≥200 crop gán nhãn: lấy mẫu cân bằng trên toàn split, lưu ảnh + csv + contact sheet
    rng = np.random.default_rng(0)
    pick = []
    for name in res:
        d = cache[name]
        for cname, c in (("player", CLS_PLAYER), ("goalkeeper", CLS_GK), ("referee", CLS_REF)):
            idx = np.flatnonzero(d["cls"] == c)
            if len(idx):
                for i in rng.choice(idx, min(len(idx), 4 if c == CLS_PLAYER else 1), replace=False):
                    pick.append((name, int(i), cname))
    pick = [pick[i] for i in rng.permutation(len(pick))][:a.n_crops]
    lab_dir = ev / f"labelled_crops_{tag}"
    lab_dir.mkdir(exist_ok=True)
    recs, ims, caps = [], [], []
    for k, (name, i, cname) in enumerate(pick):
        d, r = cache[name], res[name]
        g, p = int(r["gt"][i]), int(r["pred"][i])
        crop = d["crops"][i]
        cv2.imwrite(str(lab_dir / f"{k:03d}_{name}_{cname}_gt{g}_pred{p}.png"), crop)
        recs.append({"k": k, "seq": name, "frame": int(d["frame"][i]), "track": int(d["track"][i]), "role": cname,
                     "gt_team": g, "pred_team": p, "correct": int(g == p)})
        ims.append(crop)
        caps.append(f"{g}>{p}")
    pd.DataFrame(recs).to_csv(ev / f"labelled_crops_{tag}.csv", index=False)
    if ims:
        cv2.imwrite(str(ev / f"labelled_crops_{tag}.png"), contact_sheet(np.array(ims), caps, cols=20, scale=1))

    # phân tích lỗi: 12 clip tệ nhất + ảnh các lỗi
    worst = df.sort_values("acc_all").head(12)
    worst.to_csv(ev / f"worst_seqs_{tag}.csv", index=False)
    err_dir = ev / f"errors_{tag}"
    err_dir.mkdir(exist_ok=True)
    for name in worst.seq.head(6):
        d, r = cache[name], res[name]
        bad = np.flatnonzero((r["cls"] == CLS_PLAYER) & (r["pred"] != r["gt"]))
        bad = rng.permutation(bad)[:60]
        if len(bad):
            cv2.imwrite(str(err_dir / f"{name}_errors.png"),
                        contact_sheet(d["crops"][bad], [f"{r['gt'][i]}>{r['pred'][i]}" for i in bad], cols=20, scale=2))
    print(f"-> {ev}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Đánh giá team classifier trên SoccerNet-GSR")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("extract", "sweep", "report"):
        p = sub.add_parser(n)
        p.add_argument("--split", default="valid")
        p.add_argument("--out", default=DEFAULT_OUT)
        if n == "extract":
            p.add_argument("--data", default="data/SoccerNetGS")
            p.add_argument("--stride", type=int, default=10)
            p.add_argument("--max-seqs", type=int, default=None)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--force", action="store_true")
        if n == "report":
            p.add_argument("--config", default=None)
            p.add_argument("--margin", type=float, default=None)
            p.add_argument("--n-crops", type=int, default=300)
    a = ap.parse_args(argv)
    {"extract": cmd_extract, "sweep": cmd_sweep, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
