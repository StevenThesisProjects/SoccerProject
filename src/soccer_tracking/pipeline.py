"""Pipeline P1-P3 cũ (P6): Detect -> Homography -> Team -> Track -> Analytics, có cache và đo thời gian từng khối.
Pipeline cuối trên video thật là `run_pipeline.py` (gọi scripts/video_heatmap.py), không phải module này.

    python -m soccer_tracking.pipeline --config configs/pipeline.yaml  # chạy hết (bước đã cache được bỏ qua)
    python -m soccer_tracking.pipeline --stages team track analytics  # chỉ một số bước
    python -m soccer_tracking.pipeline --force track --set track.tracker=sort  # chạy lại track với tracker khác
    python -m soccer_tracking.pipeline --dry-run  # xem kế hoạch + trạng thái cache

Cache: sau mỗi bước ghi vân tay (cấu hình của bước + kích thước/thời gian sửa của mọi file đầu vào) vào
`<out_root>/<clip>/pipeline_cache.json`; lần sau bước được bỏ qua nếu vân tay giống và file đầu ra còn đủ.
Bước nào đổi đầu ra thì các bước sau (dùng đầu ra đó làm đầu vào) tự đổi vân tay và chạy lại.
Mỗi bước là một đối tượng `Stage` đăng ký trong `STAGES` (thêm bước mới = thêm một Stage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ORDER = ["detect", "homography", "team", "track", "analytics"]


class PipelineError(RuntimeError):
    """Lỗi người dùng sửa được (thiếu file, chưa calibrate...) - in thông điệp, không in traceback."""


@dataclass
class Ctx:
    cfg: dict
    video: Path
    clip: str
    out: Path                       # <out_root>/<clip>
    timings: dict = field(default_factory=dict)      # thông tin phụ của từng bước (breakdown)

    @property
    def dets(self) -> Path:
        return self.out / "step1" / "detections_v2.parquet"

    @property
    def H(self) -> Path:
        return self.out / "homography" / "H_per_frame.npy"

    @property
    def det_team(self) -> Path:
        return self.out / "team" / "det_team.npy"

    @property
    def tracks_dir(self) -> Path:
        return self.out / "tracks" / self.cfg["track"]["tracker"]

    @property
    def tracks_voted(self) -> Path:
        return self.tracks_dir / "tracks_voted.csv"


@dataclass
class Stage:
    name: str
    cfg_keys: Callable[[Ctx], dict]          # phần cấu hình ảnh hưởng đến kết quả (đưa vào vân tay)
    inputs: Callable[[Ctx], list[Path]]
    outputs: Callable[[Ctx], list[Path]]
    run: Callable[[Ctx], dict | None]        # trả dict thông tin phụ (thời gian chi tiết...)


# ───────────────────────── cấu hình ─────────────────────────
def load_config(path: Path | None, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    cfg = cfg or {}
    for item in overrides or []:
        if "=" not in item:
            raise PipelineError(f"--set cần dạng khoá=giá_trị, nhận '{item}'")
        k, v = item.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    defaults = {"cache": True, "profile": True, "out_root": "outputs", "model": "data/models/gsr_yolo11m_1280.pt",
                "stages": dict.fromkeys(ORDER, True), "detect": {}, "homography": {}, "team": {},
                "track": {"tracker": "D_pitch_team_oc", "h_mode": "dynamic", "team_source": "file", "render": False,
                          "h_gate": True},
                "analytics": {"config": "configs/analytics.yaml", "video": False}}
    for k, v in defaults.items():
        if isinstance(v, dict):
            cfg[k] = {**v, **(cfg.get(k) or {})}
        else:
            cfg.setdefault(k, v)
    if not cfg.get("video"):
        raise PipelineError("Thiếu `video:` trong config (hoặc --video)")
    unknown = set(cfg) - {"video", "model", "out_root", "cache", "stages", "detect", "homography", "team", "track",
                          "analytics", "profile"}
    if unknown:
        raise PipelineError(f"Khoá không hợp lệ trong config: {sorted(unknown)}")
    return cfg


def make_ctx(cfg: dict) -> Ctx:
    video = Path(cfg["video"])
    return Ctx(cfg, video, video.stem, Path(cfg["out_root"]) / video.stem)


# ───────────────────────── cache ─────────────────────────
def _stat(p: Path):
    try:
        st = p.stat()
        return [str(p), st.st_size, st.st_mtime_ns]
    except FileNotFoundError:
        return [str(p), None, None]


def fingerprint(stage: Stage, ctx: Ctx) -> str:
    blob = json.dumps({"cfg": stage.cfg_keys(ctx), "in": [_stat(p) for p in stage.inputs(ctx)]}, sort_keys=True,
                      default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _cache_path(ctx: Ctx) -> Path:
    return ctx.out / "pipeline_cache.json"


def _load_cache(ctx: Ctx) -> dict:
    p = _cache_path(ctx)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except json.JSONDecodeError:
        return {}


def status(stage: Stage, ctx: Ctx, cache: dict) -> str:
    """'cached' nếu có thể bỏ qua, ngược lại 'run'."""
    ent = cache.get(stage.name)
    if ent and ent.get("key") == fingerprint(stage, ctx) and all(p.exists() for p in stage.outputs(ctx)):
        return "cached"
    return "run"


# ───────────────────────── các bước ─────────────────────────
def _need(path: Path, hint: str):
    if not Path(path).exists():
        raise PipelineError(f"Thiếu {path}. {hint}")


def run_detect(ctx: Ctx) -> dict:
    from . import step1_detect
    d = ctx.cfg["detect"]
    _need(Path(ctx.cfg["model"]), "Đặt gsr_yolo11m_1280.pt vào đó hoặc sửa `model:`.")
    _need(ctx.video, "Kiểm tra `video:`.")
    argv = ["--model", str(ctx.cfg["model"]), "--video", str(ctx.video), "--outdir", str(ctx.out / "step1")]
    if Path("configs/step1.yaml").exists():
        argv += ["--config", "configs/step1.yaml"]
    for k in ("conf", "iou", "imgsz", "batch", "device", "max_frames"):
        if d.get(k) is not None:
            argv += [f"--{k.replace('_', '-')}", str(d[k])]
    if d.get("half") is False:
        argv.append("--no-half")
    if not d.get("save_video", False):
        argv.append("--no-video")
    step1_detect.main(argv)
    meta = json.loads((ctx.out / "step1" / "detections_v2.meta.json").read_text(encoding="utf-8"))
    return {"n_frames": meta.get("n_frames"), **(meta.get("timing") or {})}


def run_homography(ctx: Ctx) -> dict:
    from .homography import dynamic
    shots = ctx.out / "homography" / "H_shots.json"
    if not shots.exists():
        raise PipelineError(
            f"Clip mới cần calibrate homography bằng tay MỘT LẦN (thiếu {shots}):\n"
            f"  python -m soccer_tracking.homography.calibrate init  --video {ctx.video}\n"
            f"  python -m soccer_tracking.homography.calibrate click --video {ctx.video} --frame 0\n"
            f"  python -m soccer_tracking.homography.calibrate check --video {ctx.video}\n"
            "rồi chạy lại pipeline (xem docs/pipeline/02_homography.md).")
    argv = ["--video", str(ctx.video), "--outdir", str(ctx.out / "homography"), "--shots", str(shots),
            "--detections", str(ctx.dets)]
    if ctx.cfg["homography"].get("method"):
        argv += ["--method", ctx.cfg["homography"]["method"]]
    dynamic.main(argv)
    return {}


def _team_cfg_path(ctx: Ctx):
    p = ctx.cfg["team"].get("config")
    return Path(p) if p else None


def run_team(ctx: Ctx) -> dict:
    import numpy as np

    from .io import load_detections
    from .team.gsr import load_config as load_team_cfg
    from .team.run import classify_detections
    _need(ctx.dets, "Chạy bước detect trước.")
    dets, _ = load_detections(ctx.dets)
    timing: dict = {}
    tcfg = load_team_cfg(_team_cfg_path(ctx))
    pred, _, clf = classify_detections(ctx.video, dets, tcfg, int(ctx.cfg["team"].get("fit_stride", 1)), timing)
    ctx.det_team.parent.mkdir(parents=True, exist_ok=True)
    np.save(ctx.det_team, pred)
    (ctx.det_team.parent / "team_classifier.json").write_text(clf.to_json(), encoding="utf-8")
    return timing


def run_track(ctx: Ctx) -> dict:
    import pandas as pd

    from .team.smooth import smooth_tracks_df
    from .tracking import run as track_run
    t = ctx.cfg["track"]
    _need(ctx.dets, "Chạy bước detect trước.")
    src = t.get("team_source", "file")
    if src == "file" and not ctx.det_team.exists():
        raise PipelineError(
            "team_source=file nhưng chưa có det_team.npy: bật bước `team` hoặc đặt track.team_source=class")
    argv = ["--video", str(ctx.video), "--tracker", t["tracker"], "--H-mode", t.get("h_mode", "dynamic"),
            "--team-source", src, "--out-root", str(ctx.cfg["out_root"])]
    if t.get("render"):
        argv.append("--render")
    if t.get("h_gate", True) and t.get("h_mode", "dynamic") == "dynamic":
        argv.append("--h-gate")
    track_run.main(argv)
    df = pd.read_csv(ctx.tracks_dir / "tracks.csv")
    if ctx.cfg["team"].get("vote_by_track", True) and src != "none":
        d = df.rename(columns={"team_id": "team", "track_id": "id"})
        d = smooth_tracks_df(d).rename(columns={"team": "team_id", "id": "track_id"})
    else:
        d = df
    if ctx.cfg["team"].get("gk_by_position", True) and src != "none":
        from .team.goalkeeper import assign_goalkeepers
        d = assign_goalkeepers(d)
    d.to_csv(ctx.tracks_voted, index=False, float_format="%.3f")
    meta = json.loads((ctx.tracks_dir / "meta.json").read_text(encoding="utf-8"))
    return {"fps_tracking": meta.get("fps_tracking"), "elapsed_sec": meta.get("elapsed_sec"),
            "n_frames": meta.get("n_frames")}


def run_analytics(ctx: Ctx) -> dict:
    from .analytics import run as analytics_run
    a = ctx.cfg["analytics"]
    _need(ctx.tracks_voted, "Chạy bước track trước.")
    acfg = analytics_run.load_cfg(Path(a["config"]) if a.get("config") else None)
    s = analytics_run.run_analytics(ctx.tracks_voted, ctx.out / "analytics", None, ctx.video, acfg,
            make_video=bool(a.get("video", False)), max_frames=a.get("max_frames"))
    return s["timing_s"]


def _opt(p) -> list[Path]:
    return [Path(p)] if p else []


def _existing(p) -> list[Path]:
    return [Path(p)] if Path(p).exists() else []


STAGES: dict[str, Stage] = {
    "detect": Stage("detect", lambda c: {"detect": c.cfg["detect"], "model": str(c.cfg["model"])},
                    lambda c: [c.video, Path(c.cfg["model"])], lambda c: [c.dets], run_detect),
    "homography": Stage("homography", lambda c: c.cfg["homography"],
                        lambda c: [c.video, c.out / "homography" / "H_shots.json", Path("configs/homography.yaml")],
                        lambda c: [c.H], run_homography),
    "team": Stage("team", lambda c: c.cfg["team"],
                  lambda c: [c.video, c.dets, *_opt(c.cfg["team"].get("config"))],
                  lambda c: [c.det_team], run_team),
    "track": Stage("track", lambda c: c.cfg["track"],
                   lambda c: [c.dets, c.H, c.det_team, Path("configs/tracker.yaml"),
                              *_existing(c.out / "homography" / "H_gate.npz")],
                   lambda c: [c.tracks_voted], run_track),
    "analytics": Stage("analytics", lambda c: c.cfg["analytics"],
                       lambda c: [c.tracks_voted, c.video, *_opt(c.cfg["analytics"].get("config"))],
                       lambda c: [c.out / "analytics" / "summary.json"], run_analytics),
}


# ───────────────────────── điều phối ─────────────────────────
def selected_stages(cfg: dict, only: list[str] | None, skip: list[str] | None) -> list[str]:
    names = [n for n in ORDER if cfg["stages"].get(n, True)]
    if only:
        bad = set(only) - set(ORDER)
        if bad:
            raise PipelineError(f"Bước không tồn tại: {sorted(bad)}; có: {ORDER}")
        names = [n for n in ORDER if n in only]
    return [n for n in names if n not in (skip or [])]


def run_pipeline(cfg: dict, only: list[str] | None = None, skip: list[str] | None = None,
                 force: list[str] | None = None, dry_run: bool = False, stages: dict[str, Stage] | None = None,
                 log: Callable[[str], None] = print) -> dict:
    stages = stages or STAGES
    ctx = make_ctx(cfg)
    names = selected_stages(cfg, only, skip)
    force_set = set(ORDER if force == ["all"] else (force or []))
    ctx.out.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(ctx)
    use_cache = bool(cfg.get("cache", True))
    report: dict = {"clip": ctx.clip, "video": str(ctx.video), "stages": {}}
    log(f"== Pipeline: {ctx.clip}  ->  {ctx.out}")
    dirty = False                                       # một bước phải chạy -> các bước sau chạy lại
    for name in names:
        st = stages[name]
        state = "run"
        if use_cache and name not in force_set and not dirty:
            state = status(st, ctx, cache)
        dirty = dirty or state == "run"
        if dry_run:
            log(f"  [{'cache' if state == 'cached' else 'chạy '}] {name}")
            report["stages"][name] = {"status": state}
            continue
        if state == "cached":
            log(f"  [cache] {name}: dùng lại kết quả cũ ({cache[name].get('time_s', '?')} s lần chạy trước)")
            report["stages"][name] = {"status": "cached", "time_s": cache[name].get("time_s"),
                                      "info": cache[name].get("info", {})}
            continue
        log(f"  [chạy ] {name} ...")
        t0 = time.time()
        info = st.run(ctx) or {}
        dt = round(time.time() - t0, 2)
        missing = [str(p) for p in st.outputs(ctx) if not Path(p).exists()]
        if missing:
            raise PipelineError(f"Bước {name} chạy xong nhưng thiếu đầu ra: {missing}")
        cache[name] = {"key": fingerprint(st, ctx), "time_s": dt, "info": info,
                       "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _cache_path(ctx).write_text(json.dumps(cache, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        log(f"  [xong ] {name}: {dt} s")
        report["stages"][name] = {"status": "ran", "time_s": dt, "info": info}
    if not dry_run and cfg.get("profile", True):
        write_profile(ctx, report)
    return report


def write_profile(ctx: Ctx, report: dict) -> None:
    """Bảng thời gian từng khối (giây, FPS = số frame / giây) -> pipeline_profile.json + .md."""
    n = None
    for s in report["stages"].values():
        n = n or (s.get("info") or {}).get("n_frames") or (s.get("info") or {}).get("frames")
    rows = []
    total = sum((s.get("time_s") or 0) for s in report["stages"].values())
    if n is None and ctx.video.exists():
        import cv2
        cap = cv2.VideoCapture(str(ctx.video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        cap.release()
    for name, s in report["stages"].items():
        t = s.get("time_s")
        rows.append({"stage": name, "status": s["status"], "time_s": t,
                     "fps": round(n / t, 1) if (n and t) else None,
                     "share": round(t / total, 3) if (t and total) else None, "info": s.get("info", {})})
    prof = {"clip": ctx.clip, "frames": n, "total_s": round(total, 2), "stages": rows}
    (ctx.out / "pipeline_profile.json").write_text(json.dumps(prof, indent=2, ensure_ascii=False, default=str),
                                                   encoding="utf-8")
    lines = ["| Khối | Trạng thái | Thời gian (s) | FPS | Tỉ lệ |", "|---|---|---|---|---|"]
    for r in rows:
        share = f"{r['share']:.0%}" if r["share"] is not None else "-"
        lines.append(f"| {r['stage']} | {r['status']} | {r['time_s'] if r['time_s'] is not None else '-'} | "
                     f"{r['fps'] if r['fps'] is not None else '-'} | {share} |")
    lines.append(f"| **tổng** |  | **{prof['total_s']}** | {round(n / total, 1) if (n and total) else '-'} | |")
    md = "\n".join(lines)
    (ctx.out / "pipeline_profile.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pipeline P1-P3 cũ: Detect -> H -> Team -> Track -> Analytics",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    ap.add_argument("--video", default=None, help="ghi đè `video:` trong config")
    ap.add_argument("--stages", nargs="+", choices=ORDER, default=None, help="chỉ chạy các bước này")
    ap.add_argument("--skip", nargs="+", choices=ORDER, default=None, help="bỏ qua các bước này")
    ap.add_argument("--force", nargs="+", choices=[*ORDER, "all"], default=None, help="chạy lại dù đã có cache")
    ap.add_argument("--no-cache", action="store_true", help="không dùng cache (chạy lại tất cả)")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch + trạng thái cache")
    ap.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VAL",
                    help="ghi đè cấu hình, vd detect.conf=0.15 track.tracker=sort")
    a = ap.parse_args(argv)
    try:
        ov = list(a.overrides)
        if a.video:
            ov.append(f"video={a.video}")
        if a.no_cache:
            ov.append("cache=false")
        cfg = load_config(a.config if a.config.exists() else None, ov)
        run_pipeline(cfg, a.stages, a.skip, a.force, a.dry_run)
    except PipelineError as e:
        print(f"\n❌ {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
