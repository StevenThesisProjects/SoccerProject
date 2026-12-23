# Kiểm tra P0–P3 (06/10/2026)

Phạm vi: code và output của P0 (Step 1), P2 (Homography), P3 (Tracking) tại commit `4b69f5d`.
Cách kiểm tra: đọc code, chạy `pytest`, chạy lại benchmark mô phỏng, chạy thêm 2 thí nghiệm kiểm chứng
(script ở cuối file). Môi trường kiểm tra không có `torch`/`ultralytics` nên **GNN và ByteTrack chỉ được đọc code,
không chạy lại**.

## 1. Kết luận nhanh

| Hạng mục | Kết quả |
|---|---|
| Test | 17 pass, 1 skip (test cần torch) |
| Tái lập số liệu `docs/reference/tracking.md` §5.1 | **Khớp tuyệt đối** cho SORT, SORT 2 tầng, B, D, D_tuned trên sim/test |
| Thuật toán KF, Hungarian, gating, OCM/OCR/ORU, wrapper TrackEval | Đúng (chi tiết mục 2) |
| Output P0/P2/P3 trên `test_video` | Đủ file, schema đúng; thống kê không nhãn hợp lý (mục 3) |
| Rủi ro lớn nhất | Kết luận "pitch-plane tốt hơn" mới chỉ chứng minh trên **H hoàn hảo** của mô phỏng (mục 4.1) |
| Cải thiện rẻ nhất | Nội suy khoảng mất ≤ 10 frame: **+4.4 HOTA, Frag 447 → 20** trên sim (mục 4.2) |

## 2. Thuật toán – đã kiểm tra

- **KF** (`tracking/kalman.py`): predict/update đúng; update dạng Joseph. SORT KF trùng tham số gốc của Bewley
  (R = diag(1,1,10,10), P₀ = diag(10,10,10,10,1e4,1e4,1e4), Q = diag(1,1,1,1,.01,.01,1e-4)).
  Pitch KF: Q nhiễu gia tốc trắng đúng công thức; Jacobian của phép chiếu H trong `measurement_cov` đúng.
- **Hungarian** (`assoc.linear_assignment`): ∞ → 1e6 rồi lọc theo ngưỡng – đúng.
- **PitchTracker**: tầng 1 (conf cao, mọi track) → tầng 2 (conf thấp, chỉ track vừa bám ở frame trước, như ByteTrack)
  → OCR (quan sát cuối, có chặn khác đội) → sinh track. Gating theo quan sát cuối và số frame đã mất – đúng.
- **ORU**: khôi phục trạng thái KF ở quan sát cuối, predict + update bằng quỹ đạo nội suy – đúng như OC-SORT.
- **ByteTrack Ultralytics**: cột `idx` trả về là chỉ số detection gốc (Ultralytics gắn index trước khi tách tầng) nên
  việc lấy lại bbox gốc là đúng.
- **TrackEval wrapper**: `DO_PREPROC=False` nên GT không bị lọc theo class MOT17 – phù hợp dữ liệu bóng đá.
- **GNN**: không rò rỉ GT lúc chạy online; `use_team=False` mặc định nên không lệch đặc trưng team giữa train/test.
  Hai điểm lệch nhỏ so với PitchTracker: tầng conf thấp xét **mọi** track còn thừa (không chỉ track vừa bám), và OCR
  **không chặn khác đội**. Nên thống nhất khi có torch để chạy lại test.

## 3. Output trên `test_video.mp4` (218 frame, 1 shot, chưa có GT)

| Bước | File | Nhận xét |
|---|---|---|
| Step 1 | `detections_v2.parquet` (5 508 box, conf ≥ 0.1) | Đúng quyết định conf 0.1; 548 box conf < 0.5 cho tầng 2 |
| Homography | `H_per_frame.npy`, `eval/summary.json` | Lỗi 0.24 m TB, 0.66 m max – nhưng chỉ đo trên **3 frame** |
| Tracking | `tracks/<tracker>/…` | Tốc độ thô (ByteTrack, H động) median 2.4 m/s, 3 % > 10 m/s; sau pitch-KF max 9.6 m/s |

Độ nhiễu vị trí thô theo thời gian (sai phân bậc 2 của X,Y giữa 3 frame liên tiếp, cùng track):

| Nguồn | Median | P90 |
|---|---|---|
| `test_video`, ByteTrack + H động (thật) | 0.09 m | 0.29 m |
| Mô phỏng sim/test (H hoàn hảo, nhiễu bbox) | 0.20–0.30 m | 0.48–0.69 m |

→ Trên clip này, H động đủ mượt; nhiễu thật còn thấp hơn nhiễu mô phỏng.

## 4. Phát hiện cần xử lý

### 4.1 Mô phỏng dùng H hoàn hảo → cần stress test với lỗi H

`sim/scene.py` truyền H **chính xác** cho tracker. Thí nghiệm: thêm lỗi H chung cho cả frame (sim/test, 4 sequence,
`team_source=class`). Jitter = nhiễu dịch chuyển độc lập mỗi frame; drift = random walk; scale = nhiễu tỉ lệ mỗi frame.

| Lỗi H thêm vào | B_pitch HOTA / IDSW | D_tuned HOTA / IDSW | SORT pixel HOTA / IDSW |
|---|---|---|---|
| Không | 71.7 / 20 | 73.4 / 10.5 | 47.0 / 52.5 |
| Jitter 0.1 m | 71.8 / 26 | 73.3 / 13 | 47.0 / 52.5 |
| Drift 0.05 m/frame | 71.6 / 20 | 73.4 / 14 | 47.0 / 52.5 |
| Scale 1 % | 67.6 / 79 | 68.4 / 253 | 47.0 / 52.5 |
| Jitter 0.3 m | 64.3 / 121 | 54.9 / 483 | 47.0 / 52.5 |
| Jitter 0.3 + drift 0.05 + scale 1 % | 59.6 / 306 | **46.4 / 1161** | 47.0 / 52.5 |

Kết luận:

- Drift chậm gần như vô hại; **jitter frame-to-frame ≥ 0.3 m hoặc scale ~1 % (zoom)** làm IDSW tăng mạnh.
- **D_tuned kém bền hơn B** vì được tune trên H hoàn hảo (`w_iou ≈ 0.04`, cổng hẹp) → overfit mô phỏng.
- Trên `test_video` nhiễu thật thấp (mục 3) nên kết quả hiện tại vẫn đáng tin, nhưng clip có zoom/cắt cảnh nhanh sẽ rủi ro.

Đề xuất: (a) thêm tuỳ chọn lỗi H vào `sim/` và tune lại trên bộ có nhiễu; (b) đo chỉ số "nhiễu vị trí thô" ở bảng
mục 3 cho mỗi clip mới như một kiểm tra chất lượng H; (c) khi GMC báo ít inlier, tăng R hoặc lùi về IoU pixel.

### 4.2 Nội suy khoảng mất (post-processing)

Tracker chỉ xuất frame có detection khớp, nên mỗi lần detector bỏ sót 1–2 frame là tính 1 Frag và mất DetA.
Nội suy tuyến tính bbox + X,Y cho khoảng mất ≤ N frame trong cùng track (sim/test):

| Tracker | Nội suy | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|---|
| B_pitch | không | 71.7 | 77.2 | 66.7 | 86.4 | 93.1 | 20.0 | 445.8 |
| B_pitch | ≤ 10 frame | 76.0 | 81.9 | 70.6 | 88.9 | 98.6 | 15.0 | 22.5 |
| D_tuned | không | 73.4 | 77.3 | 69.7 | 89.5 | 93.3 | 10.5 | 447.5 |
| D_tuned | ≤ 10 frame | **77.8** | **82.0** | **73.8** | **92.2** | **98.8** | **9.0** | **20.5** |

Mô phỏng bỏ sót detection ngẫu nhiên nên lợi ích trên clip thật sẽ nhỏ hơn, nhưng đây là bước chuẩn (ByteTrack,
StrongSORT đều dùng) và rẻ. Nên thêm thành bước tuỳ chọn sau tracker, báo cáo cả có/không nội suy.

### 4.3 Đánh giá

- Mới có **1 clip thật 8.7 s, 1 shot, không GT**. Toàn bộ HOTA/IDF1 là mô phỏng → GT thật (7.2) là việc gấp nhất.
- Đánh giá H chỉ trên 3 frame; nên thêm frame ở đầu/giữa/cuối mỗi shot khi có clip mới.
- GNN học đặc trưng màu áo **mô phỏng**, áp lên histogram màu thật → có khoảng cách miền; cần fine-tune trên GT thật.

### 4.4 Vệ sinh repo (đã xử lý trong lần kiểm tra này)

- `tracking/run.py`: `summary.json` bị ghi đè mỗi lần chạy (chỉ còn tracker của lần cuối) → **đã sửa** để gộp kết quả.
- `.git/index.lock` treo làm Git không commit được → đã xoá. Git báo mọi file "modified" do quyền file khi chép từ
  macOS sang ổ này → đã đặt `core.fileMode false` (mỗi máy clone mới nên làm tương tự nếu gặp).
- `.venv` tạo trên macOS (1.6 GB, không chạy được trên máy này), `soccer_tracking.egg-info`, `__pycache__`,
  `.DS_Store` → đã xoá. Tạo lại môi trường theo `README.md`.
- Lưu ý: module `soccer_tracking/types.py` và `io.py` trùng tên thư viện chuẩn – luôn chạy bằng `python -m ...`
  từ gốc repo, **không** chạy `python types.py`/script từ bên trong thư mục package.

## 5. Tái lập

```bash
# sinh sim/val + sim/test như docs/reference/tracking.md, rồi:
python -m soccer_tracking.tracking.benchmark --seqs outputs/sim/test \
    --tracker sort sort_2stage B_pitch D_pitch_team_oc D_tuned --out outputs/bench/sim_test_check
```

Script của 2 thí nghiệm 4.1, 4.2 (biến đổi H bằng `E_t = [[s,0,dx],[0,s,dy],[0,0,1]] · H_t`; nội suy tuyến tính
các cột x1..y2, X_m, Y_m) có thể chuyển thành `tracking/postprocess.py` và tuỳ chọn `--h-noise` của `sim/` khi làm 4.1–4.2.
