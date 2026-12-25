"""P6 - pipeline: cache, thứ tự, buộc chạy lại, dry-run, ghi đè cấu hình (bước giả, không cần GPU/video thật)."""

import json
import time

import pytest

from soccer_tracking.pipeline import (
    PipelineError,
    Stage,
    load_config,
    run_pipeline,
    selected_stages,
)


def _fake_stages(calls, tmp):
    """detect -> team -> track -> analytics; mỗi bước đọc đầu ra bước trước và ghi file của mình."""
    def mk(name, prev):
        def run(ctx):
            calls.append(name)
            time.sleep(0.002)
            (ctx.out / f"{name}.txt").parent.mkdir(parents=True, exist_ok=True)
            (ctx.out / f"{name}.txt").write_text(name + str(time.time_ns()), encoding="utf-8")
            return {"n_frames": 100}
        return Stage(name, lambda c, n=name: c.cfg.get(n, {}),
                     lambda c, p=prev: [c.out / f"{p}.txt"] if p else [],
                     lambda c, n=name: [c.out / f"{n}.txt"], run)
    order = ["detect", "homography", "team", "track", "analytics"]
    return {n: mk(n, order[i - 1] if i else None) for i, n in enumerate(order)}


def _cfg(tmp_path, **kw):
    return load_config(None, [f"video={tmp_path / 'clip.mp4'}", f"out_root={tmp_path / 'out'}",
                              *[f"{k}={v}" for k, v in kw.items()]])


def test_run_then_cache(tmp_path):
    calls = []
    st = _fake_stages(calls, tmp_path)
    cfg = _cfg(tmp_path)
    rep = run_pipeline(cfg, stages=st, log=lambda *_: None)
    assert calls == ["detect", "homography", "team", "track", "analytics"]
    assert all(s["status"] == "ran" for s in rep["stages"].values())
    calls.clear()
    rep = run_pipeline(cfg, stages=st, log=lambda *_: None)
    assert calls == [] and all(s["status"] == "cached" for s in rep["stages"].values())
    prof = json.loads((tmp_path / "out" / "clip" / "pipeline_profile.json").read_text(encoding="utf-8"))
    assert [r["stage"] for r in prof["stages"]] == ["detect", "homography", "team", "track", "analytics"]


def test_config_change_reruns_only_downstream(tmp_path):
    calls = []
    st = _fake_stages(calls, tmp_path)
    run_pipeline(_cfg(tmp_path), stages=st, log=lambda *_: None)
    calls.clear()
    run_pipeline(_cfg(tmp_path, **{"team.fit_stride": 5}), stages=st, log=lambda *_: None)
    assert calls == ["team", "track", "analytics"]          # detect, homography giữ cache


def test_force_missing_output_and_no_cache(tmp_path):
    calls = []
    st = _fake_stages(calls, tmp_path)
    cfg = _cfg(tmp_path)
    run_pipeline(cfg, stages=st, log=lambda *_: None)
    calls.clear()
    run_pipeline(cfg, force=["track"], stages=st, log=lambda *_: None)
    assert calls == ["track", "analytics"]
    calls.clear()
    (tmp_path / "out" / "clip" / "team.txt").unlink()
    run_pipeline(cfg, stages=st, log=lambda *_: None)
    assert calls[0] == "team" and "detect" not in calls
    calls.clear()
    run_pipeline(_cfg(tmp_path, cache="false"), stages=st, log=lambda *_: None)
    assert len(calls) == 5


def test_dry_run_and_stage_selection(tmp_path):
    calls = []
    st = _fake_stages(calls, tmp_path)
    cfg = _cfg(tmp_path)
    rep = run_pipeline(cfg, dry_run=True, stages=st, log=lambda *_: None)
    assert calls == [] and rep["stages"]["detect"]["status"] == "run"
    assert selected_stages(cfg, ["track", "detect"], None) == ["detect", "track"]     # luôn theo thứ tự chuẩn
    assert selected_stages(cfg, None, ["homography"]) == ["detect", "team", "track", "analytics"]
    off = _cfg(tmp_path, **{"stages.analytics": "false"})
    assert "analytics" not in selected_stages(off, None, None)
    with pytest.raises(PipelineError):
        selected_stages(cfg, ["khong_co"], None)


def test_config_validation(tmp_path):
    with pytest.raises(PipelineError):
        load_config(None, [])                                   # thiếu video
    with pytest.raises(PipelineError):
        _cfg(tmp_path, bad_key=1)
    cfg = _cfg(tmp_path, **{"detect.conf": 0.15, "track.tracker": "sort"})
    assert cfg["detect"]["conf"] == 0.15 and cfg["track"]["tracker"] == "sort" and cfg["track"]["h_mode"] == "dynamic"
