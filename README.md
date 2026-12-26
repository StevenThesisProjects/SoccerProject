# Soccer Player Tracking & Heatmap — Capstone Design 2

Pipeline: **Detection (YOLO) → Homography → Sports-aware MOT (Pitch-plane KF + Team + OC-SORT) → Trajectory / Heatmap**. Đánh giá tracking bằng TrackEval (HOTA, IDF1, MOTA, IDSW, Frag).

## Cấu trúc

```
configs/            tham số YAML (step1.yaml, tracker.yaml, ...)
data/               video, model, GT — KHÔNG commit (xem data/README.md)
docs/schema.md      schema detections / tracks.csv / interface tracker
outputs/            kết quả chạy — KHÔNG commit
src/soccer_tracking/
  types.py          dataclass Detection, Track (interface chung)
  io.py             đọc/ghi detections (.parquet/.pkl), tracks.csv, MOT txt
  step1_detect.py   Step 1 - detection
  homography/       P2: pitch template, calibration, H theo frame, pixel->mét, đánh giá
  tracking/         P3: BaseTracker, SORT, ByteTrack (Ultralytics), Pitch-KF + OC-SORT, run/tune/benchmark
  gnn/              P3: đồ thị, MPNN edge classifier, train, GNN tracker online
  sim/              mô phỏng trận đấu + detector có GT (tune/pretrain khi chưa có GT thật)
  datasets/         sequence chuẩn, convert SportsMOT/SoccerNet, gom clip nhóm
  eval/mot.py       TrackEval wrapper (HOTA, IDF1, MOTA, IDSW, Frag)
tests/              pytest
```

## Phân công

| Thành viên | Phần phụ trách | Code | Phần có dùng AI (Claude) |
|---|---|---|---|
| Quốc Huy (@hquochuy2004) | Detection, định dạng dữ liệu | `step1_detect.py`, `io.py`, `types.py` | Claude hỗ trợ viết code và test |
| Quốc Huy | Tracking, GNN | `tracking/`, `gnn/`, `appearance.py` | Claude hỗ trợ viết code và test |
| Quốc Huy | Dữ liệu, mô phỏng, đánh giá | `datasets/`, `sim/`, `eval/`, `tests/`, CI | Claude hỗ trợ code và đáp án test |
| Quân (@quanvo25) | Homography | `homography/`, `docs/homography.md` | Claude hỗ trợ code; Quân click calibration và gán nhãn đánh giá |
| Quân | Quỹ đạo và heatmap | `analytics/` (vào repo ở bước 6) | ... |

Ba commit ngày 04/10: dabd8af (khung repo, detection) và 4b69f5d (tracking) là phần của Huy, ee499af (homography) là phần của Quân.

## Cài đặt

```bash
git clone <url-repo> && cd soccer-tracking

# Cách 1: conda
conda env create -f environment.yml && conda activate soccer-tracking

# Cách 2: venv + pip
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# Cài PyTorch đúng CUDA trước (xem https://pytorch.org/get-started/locally/), vd:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

pip install -e .           # để import soccer_tracking ở mọi nơi
pytest -q                  # kiểm tra cài đặt (không cần GPU / model)
```

## Chạy Step 1

```bash
# tải gsr_yolo11m_1280.pt vào data/models/ (link trong data/README.md), video vào data/videos/
python -m soccer_tracking.step1_detect --config configs/step1.yaml \
    --model data/models/gsr_yolo11m_1280.pt --video data/videos/clip01.mp4

# test nhanh 300 frame, không xuất video
python -m soccer_tracking.step1_detect --config configs/step1.yaml \
    --model data/models/gsr_yolo11m_1280.pt --video data/videos/clip01.mp4 --max-frames 300 --no-video
```

Output trong `outputs/clip01/step1/`: `detections_v2.parquet`, `detections_v2.meta.json`, `step1_output.mp4`, `step1_sample_frame.jpg`.

```python
from soccer_tracking.io import load_detections
dets_by_frame, meta = load_detections("outputs/clip01/step1/detections_v2.parquet")
```

## Chạy P3 Tracking

```bash
python -m soccer_tracking.appearance --video data/videos/test_video.mp4            # màu áo (tuỳ chọn)
python -m soccer_tracking.tracking.run --video data/videos/test_video.mp4 \
    --tracker bytetrack D_tuned gnn_tuned --render                                # tracks.csv/json + video
```

Chi tiết, kết quả và lệnh train GNN / tune / benchmark: [docs/tracking.md](docs/tracking.md).

## Chạy P2 Homography

Xem [docs/homography.md](docs/homography.md) mục 5 (calibrate → dynamic → project → evaluate).

Schema chi tiết: [docs/schema.md](docs/schema.md). Quy tắc branch/PR: [CONTRIBUTING.md](CONTRIBUTING.md).
