"""run_pipeline.py: tìm video và chuyển đúng tham số sang scripts/video_heatmap.py (không cần GPU)."""

import sys
import types

import pytest

import run_pipeline as rp


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo, videos = tmp_path / "soccer-tracking", tmp_path / "videos"
    (videos / "input").mkdir(parents=True)
    repo.mkdir()
    (videos / "config.yaml").write_text("tracker: gnn_reid\n", encoding="utf-8")
    (videos / "input" / "a.mp4").write_bytes(b"x")
    calls = []
    fake = types.SimpleNamespace(main=lambda argv: calls.append(argv) or 0)
    monkeypatch.setitem(sys.modules, "video_heatmap", fake)
    monkeypatch.setattr(rp, "ROOT", repo)
    monkeypatch.setattr(rp, "CONFIG", videos / "config.yaml")
    monkeypatch.chdir(repo)
    return videos, calls


@pytest.mark.parametrize("name", ["videos/input/a.mp4", "../videos/input/a.mp4", "a.mp4"])
def test_finds_video_and_forwards(env, name):
    videos, calls = env
    assert rp.main(["--video", name]) == 0
    assert calls == [["--config", str(videos / "config.yaml"), "--from", "scan",
                      "--video", str(videos / "input" / "a.mp4")]]


def test_options(env, tmp_path):
    videos, calls = env
    assert rp.main(["--all", "--skip-done", "--from", "track", "--output", str(tmp_path / "o")]) == 0
    assert calls == [["--config", str(videos / "config.yaml"), "--from", "track", "--output", str(tmp_path / "o"),
                      "--skip-done", "--all"]]


def test_missing_video_or_config(env, tmp_path, capsys):
    _, calls = env
    assert rp.main(["--video", "khong_co.mp4"]) == 2
    assert rp.main(["--all", "--config", str(tmp_path / "none.yaml")]) == 2
    assert calls == [] and "khong_co.mp4" in capsys.readouterr().err
