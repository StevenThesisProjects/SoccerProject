"""Fine-tune YOLO (khởi tạo từ COCO) trên dataset do gsr/yolo_data.py xuất ra.

    python -m soccer_tracking.gsr.yolo_train --data outputs/det/gsr_yolo/data.yaml --model yolo11m.pt --imgsz 960

Train trên split train, chọn epoch tốt nhất theo mAP trên valid (test không dùng). Khi xong, copy best.pt sang
`data/models/<name>.pt` để dùng với gsr/prepare.py (--model) như best.pt cũ. Chạy lại cùng --name sẽ train tiếp
từ last.pt nếu lần trước bị ngắt.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune YOLO trên SoccerNet-GSR")
    ap.add_argument("--data", type=Path, default=Path("outputs/det/gsr_yolo/data.yaml"))
    ap.add_argument("--model", default="yolo11m.pt", help="trọng số COCO khởi tạo (tự tải)")
    ap.add_argument("--name", default="gsr_yolo11m")
    ap.add_argument("--imgsz", type=int, default=960, help="ảnh 1920x1080; 960 giữ cầu thủ xa đủ lớn")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=float, default=-1, help="-1 = tự chọn theo VRAM (~60 %%)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--project", type=Path, default=Path("outputs/det/runs"))
    a = ap.parse_args(argv)

    from ultralytics import YOLO

    run = a.project / a.name
    last = run / "weights" / "last.pt"
    resumed = False
    if last.exists():
        try:
            print(f"↻ train tiếp từ {last}")
            YOLO(str(last)).train(resume=True)
            resumed = True
        except AssertionError as e:          # ultralytics báo lần trước đã train xong -> chỉ đo lại
            print(f"(không train tiếp: {e})")
            resumed = True
    if not resumed:
        batch = int(a.batch) if a.batch >= 1 or a.batch == -1 else a.batch
        YOLO(a.model).train(
            data=str(a.data), imgsz=a.imgsz, epochs=a.epochs, batch=batch, workers=a.workers, device=a.device,
            project=str(a.project.resolve()), name=a.name, exist_ok=True, patience=10,
            cos_lr=True, close_mosaic=5, plots=True)
    best = run / "weights" / "best.pt"
    dst = Path("data/models") / f"{a.name}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    m = YOLO(str(dst)).val(data=str(a.data), imgsz=a.imgsz, batch=8, workers=a.workers, device=a.device,
                           project=str(a.project.resolve()), name=f"{a.name}_val", exist_ok=True, plots=False)
    res = {"model": str(dst), "imgsz": a.imgsz, "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr),
           "per_class_mAP50_95": {m.names[int(c)]: float(m.box.maps[int(c)]) for c in m.box.ap_class_index}}
    (run / "val_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"✅ model -> {dst}")


if __name__ == "__main__":
    main()
