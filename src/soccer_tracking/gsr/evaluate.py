"""Bước 3/3 - chấm điểm predictions bằng sn-trackeval (bản TrackEval của SoccerNet có GS-HOTA).

    python -m soccer_tracking.gsr.evaluate --data data/SoccerNetGS --split valid

Các chế độ chấm (cùng một file predictions):
    pitch_loc   GS-HOTA chỉ xét VỊ TRÍ trên sân (bỏ role/team/số áo)  -> chỉ số chính cho tracker của nhóm
    pitch_role  + đúng vai trò (player/goalkeeper/referee/other)
    gs_hota     GS-HOTA chính thức (role + team trái/phải + số áo) -> thấp vì nhóm chưa có team side & số áo
    image       HOTA trên ẢNH (IoU bbox), như các bảng MOT thông thường
Độ tương đồng trên sân: Gaussian theo khoảng cách điểm chân, dung sai 5 m (chuẩn SoccerNet).

Đầu ra: <out>/results/{per_seq_<split>.csv, summary_<split>.csv, summary_<split>.md}
Cài: pip install git+https://github.com/SoccerNet/sn-trackeval.git  (thay TrackEval gốc, vẫn chấm MOT như cũ)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import DEFAULT_OUT

for _alias, _t in (("float", float), ("int", int), ("bool", bool)):   # TrackEval dùng alias numpy cũ
    if not hasattr(np, _alias):
        setattr(np, _alias, _t)

VARIANTS: dict[str, dict] = {
    "pitch_loc": dict(EVAL_SPACE="pitch", EVAL_SIMILARITY_METRIC="gaussian", USE_ROLES=False, USE_TEAMS=False,
                      USE_JERSEY_NUMBERS=False),
    "pitch_role": dict(EVAL_SPACE="pitch", EVAL_SIMILARITY_METRIC="gaussian", USE_ROLES=True, USE_TEAMS=False,
                       USE_JERSEY_NUMBERS=False),
    "gs_hota": dict(EVAL_SPACE="pitch", EVAL_SIMILARITY_METRIC="gaussian", USE_ROLES=True, USE_TEAMS=True,
                    USE_JERSEY_NUMBERS=True),
    "image": dict(EVAL_SPACE="image", EVAL_SIMILARITY_METRIC="iou", USE_ROLES=False, USE_TEAMS=False,
                  USE_JERSEY_NUMBERS=False),
}
KEYS = ["HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "IDSW", "Frag", "CLR_FP", "CLR_FN"]


def _trackeval():
    import trackeval
    if not hasattr(trackeval.datasets, "SoccerNetGS"):
        raise ImportError("Cần sn-trackeval: pip install git+https://github.com/SoccerNet/sn-trackeval.git")
    return trackeval


def _filter_pitch(src: Path, dst: Path) -> None:
    """Bỏ prediction không có bbox_pitch (frame không có H) - evaluator trên mặt sân yêu cầu đủ toạ độ."""
    for f in src.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["predictions"] = [p for p in d["predictions"] if p.get("supercategory") != "object" or p.get("bbox_pitch")]
        (dst / f.name).write_text(json.dumps(d), encoding="utf-8")


def _extract(r: dict) -> dict:
    out = {}
    for grp in r.values():
        for k, v in grp.items():
            if k in KEYS:
                out[k] = float(np.mean(v)) if np.ndim(v) else float(v)
    for k in ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA"):
        if k in out:
            out[k] *= 100.0
    return out


def evaluate_variant(gt_root: Path, pred_root: Path, split: str, trackers: list[str], seqs: list[str],
                     variant: str, dist_tol: float = 5.0) -> list[dict]:
    """Chạy sn-trackeval cho 1 chế độ -> list dòng {tracker, seq ('COMBINED' = toàn bộ), metric...}."""
    te = _trackeval()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        troot = tmp / f"SoccerNetGS-{split}"
        for t in trackers:
            dst = troot / t
            dst.mkdir(parents=True)
            src = pred_root / f"SoccerNetGS-{split}" / t
            if VARIANTS[variant]["EVAL_SPACE"] == "pitch":
                _filter_pitch(src, dst)
            else:
                for s in seqs:
                    shutil.copy(src / f"{s}.json", dst / f"{s}.json")
        ecfg = te.Evaluator.get_default_eval_config()
        ecfg.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_ONLY_COMBINED=True, PRINT_CONFIG=False,
                    TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
                    OUTPUT_EMPTY_CLASSES=False, DISPLAY_LESS_PROGRESS=True, BREAK_ON_ERROR=True)
        dcfg = te.datasets.SoccerNetGS.get_default_dataset_config()
        dcfg.update(GT_FOLDER=str(gt_root), TRACKERS_FOLDER=str(tmp), OUTPUT_FOLDER=str(tmp / "_out"),
                    TRACKERS_TO_EVAL=list(trackers), SPLIT_TO_EVAL=split, TRACKER_SUB_FOLDER="",
                    SEQ_INFO={s: None for s in seqs}, EVAL_DIST_TOL=dist_tol, PRINT_CONFIG=False,
                    **VARIANTS[variant])
        metrics_cfg = {"THRESHOLD": 0.5, "PRINT_CONFIG": False}
        with contextlib.redirect_stdout(io.StringIO()):
            res, _ = te.Evaluator(ecfg).evaluate(
                [te.datasets.SoccerNetGS(dcfg)],
                [te.metrics.HOTA(metrics_cfg), te.metrics.CLEAR(metrics_cfg), te.metrics.Identity(metrics_cfg)])
    rows = []
    for t in trackers:
        for s, r in res["SoccerNetGS"][t].items():
            if s not in seqs and s != "COMBINED_SEQ":      # bỏ khoá phụ (vd SUMMARIES)
                continue
            rows.append({"variant": variant, "tracker": t, "seq": "COMBINED" if s == "COMBINED_SEQ" else s,
                         **_extract(r["person"])})
    return rows


def to_markdown(summ: pd.DataFrame) -> str:
    md = []
    for v, g in summ.groupby("variant", sort=False):
        md += [f"### {v}", "", "| Tracker | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
        for _, r in g.iterrows():
            md.append(f"| {r.tracker} | " + " | ".join(
                f"{r[k]:.0f}" if k in ("IDSW", "Frag") else f"{r[k]:.1f}" for k in KEYS) + " |")
        md.append("")
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bước 3/3: chấm GS-HOTA / HOTA trên SoccerNet-GSR")
    ap.add_argument("--data", type=Path, required=True, help="thư mục SoccerNetGS gốc (chứa GT)")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--tracker", nargs="*", default=None, help="mặc định: mọi tracker đã có predictions")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--dist-tol", type=float, default=5.0, help="dung sai khoảng cách (m), chuẩn SoccerNet = 5")
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    a = ap.parse_args(argv)

    pred_root = a.out / "predictions"
    pdir = pred_root / f"SoccerNetGS-{a.split}"
    trackers = a.tracker or sorted(p.name for p in pdir.iterdir() if p.is_dir())
    seqs = sorted(p.stem for p in (pdir / trackers[0]).glob("*.json"))
    for t in trackers:
        missing = set(seqs) - {p.stem for p in (pdir / t).glob("*.json")}
        if missing:
            raise FileNotFoundError(f"{t} thiếu predictions cho {sorted(missing)[:5]}... -> chạy lại bước 2")
    rows = []
    for v in a.variants:
        print(f"… {v}")
        rows += evaluate_variant(a.data, pred_root, a.split, trackers, seqs, v, a.dist_tol)
    df = pd.DataFrame(rows)
    res = a.out / "results"
    res.mkdir(parents=True, exist_ok=True)
    df[df.seq != "COMBINED"].to_csv(res / f"per_seq_{a.split}.csv", index=False)
    summ = df[df.seq == "COMBINED"].drop(columns="seq")
    summ.to_csv(res / f"summary_{a.split}.csv", index=False)
    md = to_markdown(summ)
    (res / f"summary_{a.split}.md").write_text(
        f"# SoccerNet-GSR `{a.split}` – {len(seqs)} video\n\nGộp toàn bộ video (COMBINED). Similarity trên sân: "
        f"Gaussian, dung sai {a.dist_tol:g} m.\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
