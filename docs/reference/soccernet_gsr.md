# Đánh giá trên SoccerNet Game State Reconstruction (Task 7.x)

SoccerNet-GSR (Somers et al., CVPRW 2024) là bộ broadcast bóng đá có **nhãn tracking kèm toạ độ trên sân** cho từng
người, mỗi video 30 s, 25 fps, 1920×1080. Chỉ số chính là **GS-HOTA**: giống HOTA nhưng ghép dự đoán với GT theo
khoảng cách điểm chân **trên mặt sân** (Gaussian, dung sai 5 m). Vì vậy bộ này đánh giá đúng ý tưởng tracking trên
mặt sân của nhóm, thay cho GT tự gán nhãn (7.2) ở giai đoạn đầu.

Code: `src/soccer_tracking/gsr/`. Output mặc định: `outputs/soccernet_test/`.

> Cách chạy nhanh trên Windows: `scripts/download_gsr.py` (tải) và `scripts/run_gsr_eval.ps1` (3 bước, `gt` + `gmc`). Output:
> `outputs/soccernet_test/<gt|gmc>_<split>/`. Mô tả ngắn: [../pipeline/05_evaluation.md](../pipeline/05_evaluation.md).

## 0. Cài đặt & tải dữ liệu (một lần)

```bash
pip install SoccerNet                                                   # trình tải dữ liệu
pip install git+https://github.com/SoccerNet/sn-trackeval.git           # TrackEval bản SoccerNet (có GS-HOTA)
```

```python
from SoccerNet.Downloader import SoccerNetDownloader
d = SoccerNetDownloader(LocalDirectory="data/SoccerNetGS")
d.downloadDataTask(task="gamestate-2024", split=["valid", "test"])     # train/challenge nếu cần
```

Giải nén để có `data/SoccerNetGS/<split>/SNGS-xxx/{Labels-GameState.json, img1/}`. Kiểm tra
`info.version ≥ 1.3` trong `Labels-GameState.json`. Dữ liệu theo điều khoản SoccerNet: **không** commit, không phân phối lại.

Quy ước dùng split: **valid** để tune (`tracking.tune`), **test** để báo cáo, không tune trên test.

## 1. Quy trình 3 bước

```bash
# Bước 1 - chuẩn bị sequence (detection + H theo frame + GT)
python -m soccer_tracking.gsr.prepare --data data/SoccerNetGS --split test --det-source gt --h-mode gt
# Bước 2 - chạy tracker, xuất predictions định dạng SoccerNet
python -m soccer_tracking.gsr.track --split test --tracker bytetrack sort B_pitch D_pitch_team_oc D_tuned gnn_tuned
# Bước 3 - chấm điểm (4 chế độ)
python -m soccer_tracking.gsr.evaluate --data data/SoccerNetGS --split test
```

Chạy thử nhanh: thêm `--max-seqs 3` ở bước 1. Mỗi bước đọc output của bước trước trong `--out`
(mặc định `outputs/soccernet_test`), nên có thể chạy lại riêng từng bước.

### Bước 1 – `gsr.prepare`

| Tuỳ chọn | Ý nghĩa | Dùng khi |
|---|---|---|
| `--det-source gt` | Detection = bbox GT, conf = 1 | So sánh **thuật toán tracking** công bằng (chuẩn "public detections") |
| `--det-source yolo` | Chạy `best.pt` của nhóm trên `img1/` (tham số `configs/step1.yaml`) | Đánh giá **cả hệ thống** detection + tracking |
| `--h-mode gt` | H mỗi frame khớp từ điểm GT (3 điểm đáy bbox ↔ `bbox_pitch`) | Cận trên: calibration hoàn hảo |
| `--h-mode gmc` | Neo bằng H GT ở frame đầu mỗi shot (giả lập click calibration), lan truyền bằng GMC của P2; `--anchor-every N` để neo thêm | Đánh giá **P2 + P3 thật** của nhóm |
| `--h-mode none` | Không có H, tracker tự lùi về pixel | Đối chứng |
| `--appearance` | Tính histogram màu áo (cho `D_pitch_team_oc_app`, GNN) | Khi có `img1/` |

Đầu ra mỗi video: `seqs/<split>/SNGS-xxx/` (cùng định dạng `datasets/seq.py`, nên dùng được luôn với
`tracking.benchmark` và `tracking.tune`) và báo cáo `results/prepare_<split>.csv`:

- `H_median_m`: lỗi H so với điểm GT (mét), ≈ 0 với `h-mode gt`, là **lỗi homography của P2** với `h-mode gmc`.
- `gt_pitch_jitter_m`, `gt_speed_p95`: độ rung toạ độ sân của chính GT. Cầu thủ thật chạy ≤ ~10 m/s; nếu P95 > 15 m/s
  thì calibration của video đó rung, script sẽ cảnh báo.

### Bước 2 – `gsr.track`

Ghi `tracks/<tracker>/<video>/tracks.csv` và `predictions/SoccerNetGS-<split>/<tracker>/<video>.json`
(đúng định dạng nộp lên server SoccerNet). Điểm chân trên sân = vị trí `(X_m, Y_m)` của tracker (đã lọc KF với
tracker trên mặt sân), đổi sang toạ độ SoccerNet (gốc ở tâm sân). `team`, `jersey` để trống vì nhóm chưa làm.
Tracker thiếu thư viện (`bytetrack` cần ultralytics, `gnn*` cần torch) sẽ được bỏ qua kèm cảnh báo.

### Bước 3 – `gsr.evaluate`

| Chế độ | Ghép theo | Thuộc tính phải khớp | Dùng để |
|---|---|---|---|
| `pitch_loc` | Khoảng cách trên sân (5 m) | không | **Chỉ số chính** cho tracker của nhóm |
| `pitch_role` | như trên | vai trò (player/goalkeeper/referee/other) | Khi detector phân loại vai trò |
| `gs_hota` | như trên | vai trò + đội trái/phải + số áo | GS-HOTA chính thức; thấp cho tới khi có P4 + nhận diện số áo |
| `image` | IoU bbox trên ảnh | không | So với các bảng MOT thông thường |

**Độ tương đồng trên sân.** `sim = exp(ln(0.05) · (d / 5)²)`, với `d` là khoảng cách hai điểm chân (mét). Tại
`d = 5 m` thì `sim = 0.05`, tương đương Gaussian σ ≈ 2.04 m. HOTA lấy trung bình trên các ngưỡng 0.05…0.95; IDF1,
MOTA, IDSW và Frag dùng ngưỡng 0.5, tức `d ≈ 2.4 m`.

**So hai tracker:** `scripts/bootstrap_diff.py` tính chênh lệch từng video và khoảng tin cậy 95% bằng bootstrap theo cặp.

**Heatmap** (`scripts/heatmap_accuracy.py`): lưới 0.5 m, làm mờ Gaussian σ = 2 m, chuẩn hoá tổng bằng 1. Độ đúng là
`Σ min(A, B)` giữa heatmap dự đoán A và heatmap từ nhãn B (1 là giống hệt, 0 là không chồng nhau). Chỉ số "từng cầu
thủ" (`best_sim`) so heatmap của mỗi cầu thủ trong nhãn với heatmap của track ID khớp họ nhiều frame nhất.

Kết quả: `results/summary_<split>.md` (gộp toàn bộ video như server SoccerNet), `summary_<split>.csv`,
`per_seq_<split>.csv` (từng video, để phân tích lỗi 7.5).

## 2. Kết quả kiểm thử pipeline (chưa phải số liệu báo cáo)

Không tải được dữ liệu thật trong môi trường kiểm thử, nên pipeline được chạy trên 2 bộ thay thế; chi tiết trong
`outputs/soccernet_test/README.md`:

1. **Dữ liệu giả cùng định dạng** (`gsr.synthetic`, sinh từ `sim/`, có ảnh để chạy được `h-mode gmc`): kiểm tra
   đúng định dạng, H khớp lại chính xác (lỗi 0.00 m), GMC của P2 lỗi 0.05–0.15 m (median) và tối đa 0.75 m.
2. **Pseudo-GT từ predictions mẫu của baseline SoccerNet** (4 video test thật, `bbox_pitch` từ calibration tự động
   của baseline): toạ độ sân rung rất mạnh (tốc độ P95 57–6 215 m/s). Tracker trên mặt sân sụp (pitch-HOTA ~55)
   trong khi SORT pixel đạt 86 và chính tracker đó khi tắt H đạt 89.9 (HOTA ảnh). Điều này khớp với stress test ở
   `review_p3.md` §4.1: **chất lượng H quyết định**, cần cổng chất lượng H trước khi tin toạ độ sân.

## 3. Giải thích tracker D và GNN

**D (`D_pitch_team_oc`)** là cấu hình cuối của chuỗi ablation A→D, cost do người thiết kế:

| | Thêm gì |
|---|---|
| A `bytetrack` | Baseline: Kalman trên pixel + IoU, ghép 2 tầng conf cao/thấp |
| B `B_pitch` | Kalman trên **mặt sân** (state X, Y, Vx, Vy, mét); cost = khoảng cách trên sân + IoU; gating v ≤ 10 m/s |
| C `C_pitch_team` | + phạt mềm khi khác đội (`w_team = 0.2`) |
| D `D_pitch_team_oc` | + 3 thành phần OC-SORT: **OCM** phạt cặp lệch hướng chuyển động quan sát; **OCR** ghép lại track vừa mất bằng vị trí quan sát cuối; **ORU** khi tìm lại thì cập nhật lại Kalman bằng quỹ đạo nội suy |
| `D_tuned` | D với bộ tham số tìm bằng random search trên sim/val |

**GNN (`gnn`, `gnn_tuned`)** thay cost viết tay bằng cost **học từ dữ liệu**. Mỗi frame dựng đồ thị: node = các
quan sát của track trong 10 frame gần nhất + detection mới; cạnh nối quan sát cũ với detection mới (k láng giềng
gần nhất, trong cổng vật lý). Đặc trưng cạnh: Δt, ΔX/ΔY trên sân, IoU, tỉ lệ kích thước, khác biệt màu áo, độ lệch
so với vận tốc Kalman. Mạng message passing 4 vòng (kiểu Neural Solver, Brasó & Leal-Taixé 2020) cho xác suất "cùng
một người" trên mỗi cạnh; điểm track–detection = max các cạnh → Hungarian. Gating, OCR, sinh/xoá track dùng lại của D.
Cần `torch` + checkpoint (`outputs/gnn/.../best.pt`, hiện train trên mô phỏng). Trên sim/test: `gnn_tuned`
HOTA 73.8 so với `D_tuned` 73.4, chậm khoảng 4 lần. SoccerNet-GSR train/valid là dữ liệu thật để fine-tune GNN
(`gnn.train --init`) thay cho mô phỏng.

## 4. Việc nên làm tiếp với bộ này

1. Chạy 3 bước trên **test** với `--det-source gt --h-mode gt` (cận trên của tracking) và `--h-mode gmc`
   (đúng pipeline nhóm), rồi `--det-source yolo` (cả hệ thống).
2. Tune lại `D` trên **valid** bằng `tracking.tune --seqs outputs/soccernet_test/seqs/valid` (thay cho tune trên sim).
3. Nếu `gt_speed_p95` của GT thật vẫn cao: làm mượt H theo thời gian hoặc thêm cổng chất lượng H (tắt khoảng cách
   trên sân, dùng IoU pixel khi H rung).
4. Fine-tune GNN trên train/valid.

## 5. Xem kết quả bằng hình ảnh

```bash
python -m soccer_tracking.gsr.render --data data/SoccerNetGS --split test --seq SNGS-116 SNGS-117 \
    --tracker D_pitch_team_oc sort --out outputs/soccernet_test/gt_test            # thêm --max-frames 250 để xem nhanh
```

Ghi vào `<out>/videos/<tracker>/`: `<seq>.mp4` (khung + ID trên ảnh gốc, minimap mặt sân góc dưới phải với vệt 2 s,
vòng tròn trắng = vị trí GT) và `<seq>_pitch.png` (toàn bộ quỹ đạo của clip trên mặt sân, mỗi ID một màu). So sánh
hai tracker trên cùng video để thấy chỗ đổi ID: ID đổi màu giữa chừng = ID switch. Chạy cùng `--out` với bước 2
(`gt_test` hoặc `gmc_test`) vì lệnh đọc `<out>/tracks/<tracker>/<seq>/tracks.csv`.
