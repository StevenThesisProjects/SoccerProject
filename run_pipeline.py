"""Chạy cả pipeline trên video thật: YOLO -> homography (NBJW + GMC) -> tracker -> nối ReID -> nội suy -> heatmap.

    python run_pipeline.py --video videos/input/SNGS-021.mp4
    python run_pipeline.py --video SNGS-021.mp4 --from track   # dùng lại kết quả quét, chỉ chạy lại từ bước track
    python run_pipeline.py --video SNGS-021.mp4 --output outputs/thu  # ghi ra thư mục khác, giữ nguyên kết quả cũ
    python run_pipeline.py --all --skip-done

Đây chỉ là lệnh gọi `scripts/video_heatmap.py` với cấu hình mặc định `../videos/config.yaml`; mọi xử lý nằm ở script đó
(docs/pipeline/10_video_heatmap.md). Pipeline P1-P3 cũ (click H bằng tay): `python -m soccer_tracking.pipeline`.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT.parent / "videos" / "config.yaml"
STEPS = ["scan", "team", "track", "heat"]           # như STEPS trong scripts/video_heatmap.py


def find_video(name: str, config: Path) -> Path | None:
    """Tìm video theo: thư mục hiện tại -> thư mục chứa repo (E:\\quochuy) -> input/ cạnh file config."""
    p = Path(name)
    for c in (p, ROOT.parent / p, config.parent / "input" / p):
        if c.is_file():
            return c.resolve()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Video thật -> heatmap từng cầu thủ (gọi scripts/video_heatmap.py)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", nargs="+", help="đường dẫn video, hoặc tên file trong videos/input")
    g.add_argument("--all", action="store_true", help="mọi video trong input_dir của config")
    ap.add_argument("--config", type=Path, default=CONFIG, help="mặc định: %(default)s")
    ap.add_argument("--from", dest="start", choices=STEPS, default="scan", help="chạy lại từ bước này")
    ap.add_argument("--output", type=Path, default=None, help="thư mục kết quả (mặc định: output_dir trong config)")
    ap.add_argument("--skip-done", action="store_true", help="bỏ qua clip đã có report.md")
    a = ap.parse_args(argv)
    if not a.config.is_file():
        print(f"❌ Không thấy cấu hình {a.config}. Chỉ định bằng --config <file>.", file=sys.stderr)
        return 2
    args = ["--config", str(a.config.resolve()), "--from", a.start]
    if a.output:
        args += ["--output", str(a.output.resolve())]
    if a.skip_done:
        args.append("--skip-done")
    if a.all:
        args.append("--all")
    else:
        vids = [(v, find_video(v, a.config.resolve())) for v in a.video]
        missing = [v for v, p in vids if p is None]
        if missing:
            print(f"❌ Không thấy video: {', '.join(missing)}", file=sys.stderr)
            return 2
        args += ["--video", *(str(p) for _, p in vids)]
    sys.path.insert(0, str(ROOT / "scripts"))
    import video_heatmap
    return video_heatmap.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
