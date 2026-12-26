# Schema dữ liệu trung gian (v2.0)

Áp dụng cho mọi module. Định nghĩa code nằm ở `src/soccer_tracking/types.py` — tài liệu này và file đó phải luôn khớp nhau. Đổi schema = tăng `SCHEMA_VERSION` + PR có review của C1 và C2.

## Quy ước chung

| Mục | Quy ước |
|---|---|
| `frame_id` | 0-based, đúng thứ tự `cv2.VideoCapture` đọc. (Riêng file MOT cho TrackEval: 1-based, convert bằng `tracks_to_mot`.) |
| bbox | `(x1, y1, x2, y2)` pixel, **float**, theo kích thước ảnh gốc, đã clip vào khung ảnh |
| foot point | `(u, v) = ((x1+x2)/2, y2)` — input cho Homography |
| Toạ độ sân | mét; gốc (0,0) = góc trên-trái minimap; X theo chiều dài 105 m, Y theo chiều rộng 68 m |
| `team_id` | `0`, `1` = hai đội · `2` = trọng tài · `-1` = chưa biết |
| `track_id` | số nguyên ≥ 1, duy nhất trong 1 clip |

## 1. Detections — output Step 1

**File:** `outputs/<clip>/step1/detections_v2.parquet` (khuyến nghị) hoặc `.pkl`
**Kèm:** `detections_v2.meta.json`
**Load:**

```python
from soccer_tracking.io import load_detections
dets_by_frame, meta = load_detections("outputs/clip01/step1/detections_v2.parquet")  # {frame_id: [Detection]}
df, meta = load_detections(path, as_dataframe=True)                                   # pandas DataFrame
```

Bảng phẳng, mỗi dòng = 1 detection, sắp theo `frame_id`, `det_id`:

| Cột | dtype | Mô tả |
|---|---|---|
| `frame_id` | int32 | 0-based |
| `det_id` | int16 | thứ tự bbox trong frame (0..n-1) |
| `x1`, `y1`, `x2`, `y2` | float32 | bbox pixel |
| `conf` | float32 | điểm tin cậy YOLO, **≥ ngưỡng `config.conf` (mặc định 0.1)** |
| `class_id` | int16 | index theo `meta.class_names` |
| `class_name` | string | tên class |

Không còn trường `crop`. Cần ảnh cầu thủ (team classifier) thì cắt lại từ video: `det.crop(frame)` hoặc `det.torso_crop(frame)`.

Frame không có detection không xuất hiện trong bảng, nhưng `load_detections` vẫn trả key với list rỗng (dựa vào `meta.n_frames`).

### `detections_v2.meta.json`

| Khoá | Ý nghĩa |
|---|---|
| `schema_version` | `"2.0"` |
| `created_at`, `git_commit` | để truy vết phiên bản code tạo ra file |
| `video`, `video_info` | đường dẫn, `fps`, `width`, `height`, `total_frames` |
| `model`, `class_names` | file `.pt` và bảng `{id: name}` |
| `config` | toàn bộ tham số đã chạy (conf, iou, imgsz, device...) |
| `n_frames`, `n_detections` | để kiểm tra nhanh |
| `conf_histogram` | số detection theo các khoảng conf — kiểm tra có đủ box conf thấp cho tầng 2 tracker |

Dung lượng tham khảo: 1 500 frame × 60 box ≈ 2.5 MB parquet / 3.8 MB pkl (bản v1 có crop: hàng trăm MB–GB).

### Vì sao conf = 0.1

ByteTrack/OC-SORT ghép 2 tầng: tầng 1 dùng box conf cao (≥ `track_high_thresh`, ~0.5), tầng 2 dùng box conf thấp (0.1–0.5) để giữ track khi cầu thủ bị che. Lọc 0.7 ngay ở Step 1 sẽ làm mất toàn bộ tầng 2 → tăng IDSW/Frag. Step 1 lưu hết từ 0.1, việc chia ngưỡng do tracker quyết định (`configs/tracker.yaml`). Yêu cầu: `track_low_thresh ≥ step1.conf`.

## 2. Tracks — output Tracker (`tracks.csv`)

**File:** `outputs/<clip>/tracks/<tên_cấu_hình>/tracks.csv` — CSV có header, 1 dòng = 1 track tại 1 frame, sắp theo `frame_id`, `track_id`.

| Cột | dtype | Mô tả |
|---|---|---|
| `frame_id` | int32 | 0-based |
| `track_id` | int32 | ≥ 1 |
| `x1`, `y1`, `x2`, `y2` | float32 | bbox pixel (detection khớp, hoặc KF dự đoán nếu `is_predicted=1`) |
| `conf` | float32 | conf của detection khớp; 0 nếu chỉ dự đoán |
| `class_id` | int16 | theo detector |
| `team_id` | int8 | 0/1/2/-1 |
| `u`, `v` | float32 | foot point pixel |
| `X_m`, `Y_m` | float32 | toạ độ sân (mét); để trống (NaN) nếu chưa có H |
| `is_predicted` | int8 | 1 = không có detection khớp ở frame này |

Ví dụ:

```csv
frame_id,track_id,x1,y1,x2,y2,conf,class_id,team_id,u,v,X_m,Y_m,is_predicted
0,1,812.400,331.200,846.900,420.800,0.912,2,0,829.650,420.800,48.213,30.507,0
0,2,1020.000,310.500,1049.300,395.100,0.143,2,1,1034.650,395.100,55.902,28.114,0
```

Đọc/ghi: `save_tracks_csv(tracks, path)`, `load_tracks_csv(path)` (tự kiểm tra thiếu cột).
TrackEval: `tracks_to_mot("tracks.csv", "tracks_mot.txt")` → `frame(1-based),id,left,top,w,h,conf,-1,-1,-1` (mặc định bỏ dòng `is_predicted=1`).

## 3. Interface tracker (v2)

```python
from soccer_tracking.tracking import BaseTracker, run_tracker

class MyTracker(BaseTracker):
    def update(self, frame_id, detections, H=None, teams=None, appearance=None) -> list[Track]: ...

tracks = run_tracker(tracker, dets_by_frame, H_per_frame, teams_by_frame, appearance_by_frame, n_frames=N)
```

- `detections`: **toàn bộ** detection của frame (kể cả conf thấp), đã lọc class (không có bóng).
- `H`: 3×3 ảnh→sân (mét) của frame, hoặc `None`/NaN.
- `teams`: list `team_id` cùng thứ tự `detections` (0/1 đội, 2 trọng tài, -1 chưa biết), hoặc `None`.
- `appearance` (thêm ở v2, tuỳ chọn): `(N, 48)` histogram màu áo (`soccer_tracking.appearance`), hoặc `None`.

Đã cài: `bytetrack` (Ultralytics), `sort`, `pitch` (B/C/D), `gnn` — chọn bằng tên trong `configs/tracker.yaml`.

### Đầu ra tracker (`python -m soccer_tracking.tracking.run`)

`outputs/<clip>/tracks/<tên_tracker>/`:

| File | Nội dung |
|---|---|
| `tracks.csv` | schema mục 2 (dùng cho cả tracker cổ điển và GNN) |
| `tracks_mot.txt` | MOTChallenge cho TrackEval (frame 1-based, bỏ dòng `is_predicted`) |
| `tracks.json` | gom theo track: `{track_id, team_id, class_id, frames[], t_sec[], X[], Y[], u[], v[], conf[]}` (NaN → null) |
| `meta.json` | cấu hình, thời gian, thống kê không cần GT, `metrics` nếu có GT |

`outputs/<clip>/tracks_baseline.csv` (+ `_mot.txt`): ByteTrack baseline giao M4 (Task 3.2).

### Sequence chuẩn (tune tracker / train GNN) — `datasets/seq.py`

`<seq>/seqinfo.json, detections_v2.parquet, gt.txt (MOT), [H_per_frame.npy], [appearance.npy], [det_team.npy]`.
Tạo từ clip nhóm: `python -m soccer_tracking.datasets.from_clip --video ... --split train`;
từ SportsMOT/SoccerNet: `python -m soccer_tracking.datasets.convert_mot ...`; mô phỏng: `python -m soccer_tracking.sim.make_dataset`.

## 4. Homography (P2, chi tiết: docs/reference/homography.md)

Thư mục `outputs/<clip>/homography/`:

| File | Nội dung |
|---|---|
| `H_shots.json` | Danh sách shot `{shot_id, start, end, anchors[]}`; mỗi anchor `{frame, H, points[{name,u,v,X,Y,inlier}], rmse_m, rmse_px, refined, line_residual_px}` |
| `H_per_frame.npy` | `float64 (N, 3, 3)`, `H[t]`: pixel frame t → mét; **NaN** = không có H (shot chưa calibrate / mất bám) |
| `H_per_frame.json` | `frames[t] = {frame, shot_id, status, n_inliers, keyframe, line_median_px, drift}`; status ∈ `anchor, tracked, reanchored, held, lost, no_anchor` |
| `detections_pitch.parquet` | detections_v2 + `u, v` (foot point px), `X_m, Y_m` (float32, NaN nếu không có H), `in_pitch` (bool, margin `projection.pitch_margin_m`) |
| `landmarks_gt.json` | `[{frame, name, u, v, annotator}]` — nhãn đánh giá H (Task 2.6) |
| `eval/` | `reprojection_errors.csv`, `summary.json`, `error_over_time.png` |

Dùng trong tracker: `H = np.load(".../H_per_frame.npy")` rồi `tracker.update(frame_id, dets, H=H[frame_id] if np.isfinite(H[frame_id]).all() else None)`.

## 5. Analytics & team (P4–P5)

### Quỹ đạo cầu thủ (P5) – `outputs/<clip>/analytics/trajectories.csv|json`

CSV, mỗi dòng 1 cầu thủ ở 1 frame, cột đầu là schema bắt buộc: `player_id, team, frame, X_m, Y_m`, kèm `t_s, X_raw, Y_raw, is_interp, class_id`.
`team`: 0/1 hai đội, 2 trọng tài, −1 chưa biết (hằng số theo track). `X_m, Y_m` là vị trí **đã làm mịn** (Savitzky–Golay nhẹ); `X_raw, Y_raw` là gốc.
JSON: `{"meta": {fps, pitch_m, columns, team_codes, n_players, ...}, "players": {"<id>": {team, class_id, frames[], X_m[], Y_m[]}}}`.
Bảng thống kê: `player_stats.csv` (`distance_m, mean_speed_ms, max_speed_ms/kmh, max_accel_ms2, max_decel_ms2, high_speed_dist_m, sprint_time_s, clipped_ratio`), `team_stats.csv`.
Mô tả: `docs/pipeline/07_analytics.md`.

### Đội theo detection (P4) – `outputs/<clip>/team/det_team.npy`

`int8 (N_det,)` cùng thứ tự dòng `detections_v2` (frame tăng dần, rồi thứ tự trong frame); 0/1 đội, 2 trọng tài, −1 chưa biết.
Đọc tự động bởi `tracking.run --team-source file`. Mô tả: `docs/pipeline/06_team_classifier.md`.

## 6. File khác (sẽ chốt khi tới task tương ứng)

| File | Owner | Ghi chú |
|---|---|---|
| `trajectories.csv`: `track_id, team_id, frame_id, t_sec, X_m, Y_m` | M5 | Task 5.1 |
| `gt.txt` (MOT 1.1, 1-based) | M4 | Task 7.2 |
