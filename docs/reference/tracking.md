# P3 – Tracking: ghi chú nghiên cứu, thiết kế & kết quả

Owner: C1 · Code: `src/soccer_tracking/tracking/`, `src/soccer_tracking/gnn/` · Config: `configs/tracker.yaml`

---

## 1. Tracking-by-detection cổ điển (Task 3.1 – mục 1, 2)

### 1.1 Kalman Filter

Giả thiết hằng vận tốc. Xem `tracking/kalman.py`, trong đó update cài dạng Joseph cho ổn định số học.

| Bước | Công thức |
|---|---|
| Predict | $x \leftarrow Fx,\quad P \leftarrow FPF^\top + Q$ |
| Update | $y = z - Hx,\quad S = HPH^\top + R,\quad K = PH^\top S^{-1},\quad x \leftarrow x + Ky,\quad P \leftarrow (I-KH)P$ |

So sánh hai cách đặt state:

| | SORT (pixel) | Pitch-plane (đề xuất) |
|---|---|---|
| State | $[u, v, s, r, \dot u, \dot v, \dot s]$ (tâm, diện tích, tỉ lệ khung) | $[X, Y, V_x, V_y]$ (mét), $dt = 1/\text{fps}$ |
| Q | hằng (theo SORT) | nhiễu gia tốc trắng: $Q = GG^\top\sigma_a^2$ với $G = [dt^2/2,\ dt]^\top$ |
| R | hằng | $R = J\,\Sigma_{px}\,J^\top$, trong đó $J = \partial(X,Y)/\partial(u,v)$ tại foot point. Cầu thủ ở xa camera thì R lớn hơn |
| Khi camera pan/zoom | vận tốc pixel sai lệch, P bùng nổ | không đổi vì toạ độ sân đứng yên |

### 1.2 Hungarian

- Bài toán gán 1–1 với tổng cost nhỏ nhất, độ phức tạp $O(n^3)$, dùng `scipy.optimize.linear_sum_assignment`.
- Sau khi gán, bỏ các cặp có cost > ngưỡng.
- Gating: đặt $\infty$ cho các cặp không thể xảy ra, ví dụ cầu thủ di chuyển > 10 m/s.

### 1.3 Các tracker tham khảo

| Tracker | Ý tưởng chính | Dùng gì trong dự án |
|---|---|---|
| **SORT** (Bewley 2016) | KF pixel + Hungarian IoU; `min_hits`, `max_age` | Baseline cổ điển tự cài (`sort`) |
| DeepSORT (Wojke 2017) | Thêm ReID appearance + Mahalanobis gating + matching cascade | Ý tưởng cost màu áo (`w_app`) |
| **ByteTrack** (Zhang, ECCV 2022) | Ghép **cả detection conf thấp**: tầng 1 conf cao, tầng 2 conf thấp với track còn thừa | Baseline A (Ultralytics) và cơ chế 2 tầng trong tracker của mình |
| **OC-SORT** (Cao, CVPR 2023) | Tin vào **quan sát** thay vì KF khi bị che: ORU (cập nhật lại bằng quỹ đạo ảo), OCM (phạt lệch hướng chuyển động quan sát), OCR (ghép lại bằng quan sát cuối) | `tracking/oc.py`, cấu hình D |
| **BoT-SORT** (Aharon 2022) | KF [x, y, w, h] cải tiến, **GMC** (bù chuyển động camera), fuse ReID + IoU | GMC đã làm ở P2; thay vì bù trên pixel thì track luôn trên mặt sân |

### 1.4 Metric: HOTA (Luiten et al., IJCV 2021)

Với mỗi ngưỡng localization $\alpha \in \{0.05, \dots, 0.95\}$:

$$
\text{DetA}_\alpha = \frac{|TP|}{|TP|+|FN|+|FP|},\qquad
\text{AssA}_\alpha = \frac{1}{|TP|}\sum_{c\in TP}\frac{|TPA(c)|}{|TPA(c)|+|FNA(c)|+|FPA(c)|},\qquad
\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha\cdot\text{AssA}_\alpha}
$$

HOTA là trung bình của $\text{HOTA}_\alpha$ trên mọi $\alpha$. So với các metric khác:

- **MOTA** bị detection chi phối, không phản ánh chất lượng liên kết ID.
- **IDF1** thiên về liên kết, nhưng phụ thuộc vào một phép gán toàn cục.
- **HOTA** cân bằng cả phát hiện lẫn liên kết.

Báo cáo đủ HOTA / DetA / AssA / IDF1 / MOTA / IDSW / Frag. Wrapper TrackEval: `eval/mot.py`, đã đối chiếu IDF1/MOTA/IDSW khớp với py-motmetrics.

---

## 2. GNN cho MOT (Task 3.1 – mục 3, 4)

| | **Neural Solver (MPNTrack)** – Brasó & Leal-Taixé, CVPR 2020 | **SUSHI** – Cetintas, Brasó & Leal-Taixé, CVPR 2023 | **GNN3DMOT** – Weng, Wang, Held & Kitani, CVPR 2020 |
|---|---|---|---|
| Bài toán | MOT là min-cost flow trên đồ thị | Hợp nhất tracking ngắn hạn và dài hạn | 3D MOT online (LiDAR + ảnh) |
| Node / Edge | node = detection; edge = cặp detection khác frame trong cửa sổ | Phân cấp: mức 1 node = detection; mức sau node = tracklet của mức trước, cửa sổ thời gian tăng dần | Đồ thị 2 phía: track hiện có ↔ detection mới |
| Cơ chế | **Time-aware message passing**: gom tin nhắn từ quá khứ và tương lai riêng rẽ; edge classification; làm tròn cho thoả ràng buộc flow | Cùng một MPN dùng lại ở mọi cấp (*graph hierarchy*); mỗi cấp gộp tracklet | GNN cho node track/det trao đổi đặc trưng (motion 2D/3D + appearance), hồi quy affinity, rồi Hungarian |
| Online/offline | Offline (theo batch) | Offline, scale được tới video dài | **Online** |
| Ý nghĩa cho nhóm | Kiến trúc MPN và loss edge classification | Hướng mở rộng: nối tracklet dài hạn (thay cho OCR) | Thiết kế online gần nhất với `GNNTracker` |

### PyTorch Geometric

`Data(x, edge_index, edge_attr, y)` lưu một đồ thị. `DataLoader` gộp nhiều đồ thị thành một đồ thị không liên thông (batch), tự cộng offset cho `edge_index`.

Message passing có 3 bước: *message* trên cạnh, *aggregate* tại node (`torch_geometric.utils.scatter`, hoặc lớp `MessagePassing`), *update*.

Bài toán **edge classification**:

1. Cập nhật embedding cạnh từ embedding của 2 node đầu cuối.
2. MLP trên embedding cạnh → logit.
3. Loss BCE có `pos_weight`, hoặc focal loss khi nhãn mất cân bằng.

Cài trong `gnn/model.py` theo kiểu Neural Solver: cập nhật cả node lẫn edge, tách tin nhắn quá khứ/tương lai, loss tính trên các bước cuối.

---

## 3. Tóm tắt so sánh 1 trang (Task 3.1 – mục 5)

| Phương pháp | Không gian motion | Liên kết | Xử lý che khuất | Camera pan/zoom | Ưu | Nhược | Vai trò trong dự án |
|---|---|---|---|---|---|---|---|
| SORT | Pixel KF | IoU + Hungarian | Không (`max_age`) | Kém | Đơn giản, nhanh | ID switch nhiều | Baseline tự cài |
| ByteTrack | Pixel KF | IoU 2 tầng (cao/thấp) | Tận dụng box conf thấp | Kém | Mạnh, dễ dùng | Vẫn trên pixel | **A** (baseline) |
| OC-SORT | Pixel KF + quan sát | IoU + OCM | OCR, ORU | Trung bình | Bền khi che khuất, chuyển động phi tuyến | Vẫn trên pixel | Lấy OCM/OCR/ORU → **D** |
| BoT-SORT | Pixel KF + GMC | IoU + ReID | Buffer + ReID | Tốt (GMC) | SOTA ở MOT17 | ReID nặng; cầu thủ cùng đội giống nhau | Ý tưởng GMC (đã có ở P2) |
| **Pitch-KF (B/C/D)** | **Mét trên sân** | D_BEV + IoU + team + OCM, 2 tầng | OCR, ORU, gating 10 m/s | **Tốt (bất biến)** | Vật lý thật; tận dụng H | Phụ thuộc chất lượng H | Phương pháp chính |
| Neural Solver | Học được | Edge classification (offline) | Cửa sổ dài | Tuỳ feature | Học cost thay cho chỉnh tay | Offline, cần GT để train | Nền tảng của GNN |
| SUSHI | Học được, phân cấp | Nhiều cấp | Rất dài hạn | Tuỳ feature | SOTA dài hạn | Phức tạp, offline | Hướng phát triển |
| GNN3DMOT | 3D | GNN affinity + Hungarian | KF + buffer | – | Online | Cần 3D | Mẫu thiết kế online |
| **GNNTracker (nhóm)** | Mét + pitch-KF prior | MPN edge score → Hungarian | OCR (dùng lại) | **Tốt** | Học cost, vẫn online | Cần dữ liệu GT để train/fine-tune | So sánh với D |

---

## 4. Thiết kế đã cài

### 4.1 Interface

```python
tracker.update(frame_id, detections, H=None, teams=None, appearance=None) -> list[Track]
```

Mọi tracker dùng chung interface này: `bytetrack`, `sort`, `pitch` (B/C/D) và `gnn`. Chọn tracker bằng tên trong `configs/tracker.yaml`:

```bash
python -m soccer_tracking.tracking.run --video data/videos/clip.mp4 --tracker D_pitch_team_oc gnn --render
```

### 4.2 Tracker cổ điển trên mặt sân (`tracking/pitch_tracker.py`)

$$
C = \frac{w_{dist}\min(D_{BEV}/d_{norm}, 1) + w_{IoU}(1-\text{IoU})}{w_{dist}+w_{IoU}} + w_{team}\,\text{Cost}_{team} + w_{app}\,\text{Cost}_{app} + w_{ocm}\,\text{Cost}_{OCM}
$$

- **IoU** tính giữa detection và bbox dự đoán, trong đó bbox dự đoán = điểm KF trên sân chiếu ngược về ảnh theo $H_t^{-1}$. Nhờ đó IoU cũng đã được bù chuyển động camera.
- **Gating:** $\lVert XY_{last\_obs} - XY_{det} \rVert \le v_{max}\,\Delta t + \text{margin}$.
- **Thứ tự ghép trong mỗi frame:**
  1. Tầng 1: detection conf cao.
  2. Tầng 2: detection conf thấp với các track vừa bám ở frame trước.
  3. OCR: ghép lại bằng quan sát cuối.
  4. Sinh track mới.
- **Fallback:** frame không có H thì tự lùi về IoU trên pixel.

Các cấu hình ablation:

| Tên | Thành phần |
|---|---|
| A | `bytetrack` |
| B | pitch-KF + D_BEV/IoU, 2 tầng |
| C | B + team |
| D | C + OCM/OCR/ORU |

`team_source`:

- `class`: trọng tài lấy theo class của detector.
- `mock`: tất cả = 0, đúng theo kế hoạch.
- `file`: đọc `outputs/<clip>/team/det_team.npy` do M3 xuất.

### 4.3 GNN (`gnn/`)

**Dữ liệu** (`graph.py`):

- Đồ thị theo cửa sổ K frame.
- Cạnh nối mỗi node với `k_neighbors` node gần nhất ở mỗi frame quá khứ, trong cổng vật lý.
- Nhãn cạnh = cùng ID GT. Ghép detection với GT bằng IoU ≥ 0.5.

**Đặc trưng:**

| Loại | Thành phần |
|---|---|
| Node | X, Y (mét); u, v; w, h; conf; cờ có toạ độ; vận tốc prior từ pitch-KF; histogram màu áo 48 bin |
| Edge | Δt; ΔX, ΔY; d/gate; Δu, Δv; log tỉ lệ w, h; IoU; khoảng cách màu; độ lệch vận tốc so với KF; cùng đội |

Toạ độ sân có cờ riêng nên vẫn train chung được với dataset công khai không có H. Detection của frame hiện tại không có vận tốc prior, cả lúc train lẫn lúc chạy online.

**Model** (`model.py`): EdgeMPN, 4 bước message passing, ẩn 48/32, BCE có `pos_weight` hoặc focal.

**Train** (`train.py`):

- Tự dùng cuda nếu có (chạy được trên Kaggle).
- `--init` để fine-tune từ checkpoint.
- `--no-bev`, `--no-app`, `--no-vel` để chạy ablation.
- Log ra `log.csv`, `metrics.json` (F1, AUC, AP, precision, recall).

**Tracker online** (`tracker.py`):

1. Cửa sổ K frame: các quan sát của track + detection hiện tại.
2. Điểm cạnh từ MPN → điểm track–det = max.
3. Gating bằng pitch-KF.
4. Hungarian 2 tầng.
5. **OCR dùng lại `tracking.oc.ocr_associate`** cho track mất lâu hơn K frame.
6. Sinh/xoá track như tracker cổ điển.

**Dữ liệu train:**

| Nguồn | Cách lấy |
|---|---|
| Mô phỏng (`sim/`) | Sinh sẵn train/val/test **chia theo sequence** |
| Dataset công khai | `datasets/convert_mot.py`: SportsMOT (CC BY-NC 4.0, đăng ký CodaLab, chỉ lấy phần football), SoccerNet-Tracking (`pip install SoccerNet`, đọc điều khoản trên soccer-net.org) |
| Clip của nhóm | `datasets/from_clip.py`, sau khi M4 có GT |

---

## 5. Kết quả

> ⚠️ **Toàn bộ số liệu có GT trong mục 5 là trên dữ liệu MÔ PHỎNG** (`sim/`), viết trước khi nhóm có SoccerNet-GSR. Kết quả trên 49 video test thật của SoccerNet-GSR nằm trong mô tả PR bước 3 (Tracking).
>
> Cách mô phỏng:
> - 22 cầu thủ + 1 trọng tài, đội hình co cụm ngẫu nhiên.
> - Camera broadcast pan/zoom; detector có nhiễu bbox, mất detection khi bị che, có false positive.
> - Bộ dữ liệu: 16 sequence train, 4 val, 4 test, mỗi sequence 500 frame, **chia theo sequence**.
>
> Các con số dùng để: kiểm thử code, so sánh tương đối và chọn hướng. Phải chạy lại trên clip thật khi M4 có GT, bằng cùng một lệnh `benchmark`.

### 5.1 Ablation trên sim/test

Lệnh chạy: `python -m soccer_tracking.tracking.benchmark --seqs outputs/sim/test ...`. Trung bình trên 4 sequence, `team_source = class`.

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | FPS* |
|---|---|---|---|---|---|---|---|---|
| A) ByteTrack (Ultralytics, pixel) | 61.5 | 73.4 | 51.7 | 72.5 | 87.9 | 59.0 | 447.5 | 380 |
| SORT tự cài (pixel KF + IoU) | 47.0 | 65.3 | 34.2 | 55.3 | 77.8 | 52.5 | 457.2 | 538 |
| SORT + 2 tầng | 48.7 | 67.4 | 35.6 | 56.6 | 80.4 | 51.5 | 407.5 | 518 |
| B) Pitch-KF + D_BEV/IoU, 2 tầng | 71.7 | 77.2 | 66.7 | 86.4 | 93.1 | 20.0 | 445.8 | 317 |
| C) B + team¹ | 71.7 | 77.2 | 66.7 | 86.4 | 93.1 | 20.0 | 445.8 | 318 |
| D) C + OCM/OCR/ORU | 71.9 | 77.3 | 66.9 | 86.8 | 93.2 | 18.0 | 447.5 | 251 |
| **D_tuned** (random search) | 73.4 | 77.3 | 69.7 | 89.5 | 93.2 | 10.5 | 447.5 | 258 |
| GNN (mặc định) | 72.8 | 77.4 | 68.6 | 88.4 | 93.5 | 10.2 | 446.2 | 52 |
| **GNN_tuned** | **73.8** | **77.5** | **70.3** | **90.2** | **93.6** | **9.5** | 448.0 | 68 |
| GNN bỏ BEV | 71.5 | 77.5 | 66.0 | 86.2 | 93.4 | 16.8 | 446.5 | 41 |
| GNN bỏ màu áo | 71.2 | 77.5 | 65.6 | 86.1 | 93.4 | 14.5 | 447.8 | 55 |
| GNN bỏ BEV + màu áo | 70.2 | 77.4 | 63.7 | 84.7 | 93.3 | 24.0 | 447.5 | 41 |

\* FPS chỉ tính phần tracking, CPU 2 nhân, không gồm detection.
¹ Với `team_source = class` chỉ biết đội của trọng tài, nên C trùng B. Tác dụng thật của team cost xem mục 5.3.

**Nhận xét:**

- **Chuyển sang mặt sân là bước tăng lớn nhất.** HOTA tăng từ 61.5 (A) lên 71.7 (B), IDSW giảm từ 59 xuống 20. Đúng như chẩn đoán của GVHD: KF trên pixel không chịu được khi camera pan/zoom.
- **OC (D) giúp ít khi chưa tune.** Sau khi tune (D_tuned), IDSW giảm còn 10.5 và AssA tăng thêm 2.8. Bộ tham số tốt nhất gần như bỏ hẳn IoU (`w_iou ≈ 0.04`) và chỉ dựa vào D_BEV.
- **GNN tốt nhất về liên kết** (AssA 70.3, IDF1 90.2), nhưng chỉ hơn D_tuned 0.4 HOTA và chậm hơn khoảng 4 lần.
- **Ablation feature GNN:** bỏ toạ độ sân hoặc bỏ màu áo đều làm AssA giảm khoảng 4.5; bỏ cả hai thì IDSW tăng gấp 2.5 lần. Như vậy cả BEV lẫn màu áo đều có đóng góp.
- **DetA và Frag gần như không đổi giữa các tracker.** Hai chỉ số này do detector quyết định. Cần cải thiện recall detection (Task 1.6) để tăng tiếp.

### 5.2 GNN – phân loại cạnh trên sim/val

| Model | Edge F1 | Precision | Recall | AUC | AP |
|---|---|---|---|---|---|
| Đầy đủ (BEV + màu áo + vận tốc) | 0.996 | 0.995 | 0.997 | 0.9994 | 0.9996 |
| Bỏ BEV | 0.991 | 0.985 | 0.996 | 0.9996 | 0.9988 |
| Bỏ màu áo | 0.991 | 0.988 | 0.994 | 0.9985 | 0.9990 |
| Bỏ cả hai | 0.982 | 0.969 | 0.994 | 0.9991 | 0.9978 |

Cách train: K = 10, k = 3 neighbor, BCE, 10 epoch, CPU khoảng 1 phút/epoch.

Edge F1 rất cao vì đa số cạnh ứng viên đã qua gating nên "dễ". Chênh lệch thật sự chỉ lộ ra ở metric tracking (mục 5.1). Báo cáo nên nêu cả hai.

### 5.3 Team cost khi team classifier có lỗi

Thí nghiệm: dùng đội thật của mô phỏng, đảo ngẫu nhiên x% nhãn ở mức từng detection. Tracker D_tuned, chạy trên sim/val.

| Lỗi team | w_team = 0 | 0.2 | 0.5 | 1.0 (phạt tối đa) |
|---|---|---|---|---|
| 0 % | IDSW 11.2 | 7.0 | 6.0 | 6.0 |
| 5 % | 11.2 | **8.0** | 9.5 | 47.2 (Frag ×2) |
| 15 % | 11.2 | **11.5** | 20.2 | **1446** (HOTA 65.4) |

**Kết luận:** dùng **phạt mềm `w_team ≈ 0.2`**. Mặc định của config đã đổi theo. Cost_team = 1.0 như đề xuất ban đầu chỉ an toàn khi team classifier gần như không sai. Đề nghị M3 làm mượt team theo track (Task 4.4) trước khi tăng w_team.

### 5.4 `test_video.mp4` (chưa có GT – thống kê không cần nhãn)

Clip có khoảng 23 người trong khung hình, dài 218 frame.

| Tracker | Số ID | Độ dài track TB (frame) | Track < 1 s |
|---|---|---|---|
| A) ByteTrack | 37 | 134 | 12 |
| SORT | 38 | 125 | 11 |
| B) Pitch-KF | 36 | 139 | 6 |
| D) + OC | 30 | 168 | 2 |
| D_tuned | 31 | 162 | 3 |
| GNN | 29 | 175 | 3 |
| GNN_tuned | 28 | 183 | 2 |

Ít ID hơn và track dài hơn là dấu hiệu tốt, nhưng **không thay được HOTA/IDF1**: ít ID cũng có thể do gộp nhầm. Video kiểm tra: `outputs/test_video/tracks/<tracker>/tracks.mp4`.

### 5.5 Việc tiếp theo

> Kết quả kiểm tra độc lập (stress test lỗi H, nội suy khoảng mất): [review_p3.md](review_p3.md).

1. **M4:** gán GT 3–5 clip (Task 7.2). Chạy `datasets.from_clip` để tạo sequence, rồi chạy `tracking.benchmark` và `tracking.tune` trên clip val thật để chốt cấu hình. Baseline giao M4: `outputs/test_video/tracks_baseline.csv` và `_mot.txt`.
2. **GNN:**
   - Pretrain trên sim + SportsMOT football + SoccerNet-Tracking (`datasets.convert_mot`, chạy GPU trên Kaggle).
   - Fine-tune bằng `--init` trên clip nhóm (ví dụ 3/1/1 clip).
   - Tune lại `window`, `edge_thresh`.
3. **M3:** xuất `outputs/<clip>/team/det_team.npy` (cùng thứ tự dòng với detections). Tracker tự đọc khi chạy với `team_source: file`.
4. Thêm cấp tracklet kiểu SUSHI nếu muốn nối track dài hạn tốt hơn OCR.

## 6. Kết quả trên SoccerNet-GSR (dữ liệu thật)

49 video test, YOLO11m 1280 đã bỏ box trùng, H tự động (NBJW fine-tune + GMC), chia đội theo tracklet, nối track bằng
ReID ở ngưỡng 0.6, nội suy khe tối đa 25 frame. Chấm trên mặt sân bằng sn-trackeval; mọi dòng dùng cùng detection, H và
hậu xử lý.

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag |
|---|---|---|---|---|---|---|---|
| SORT | 76.7 | 80.2 | 73.3 | 83.6 | 83.5 | 1320 | 2375 |
| ByteTrack | 77.4 | 81.4 | 73.6 | 83.6 | 84.9 | 1216 | 2263 |
| gnn_real (GNN không ReID) | 80.3 | 83.7 | 77.0 | 86.2 | 87.5 | 926 | 1455 |
| B_tuned (Kalman trên sân) | 80.9 | 84.3 | 77.6 | 86.5 | 88.2 | 952 | 1542 |
| gnn_reid | 81.0 | 84.0 | 78.1 | 86.8 | 88.0 | 883 | **1441** |
| gnn_real, sigma_a = 6 | 80.5 | 83.8 | 77.4 | 86.4 | 87.5 | 956 | 1503 |
| gnn_reid, sigma_a = 6 | 81.3 | 84.1 | 78.6 | 87.0 | 88.0 | 895 | 1470 |
| **B_tuned_reid** (Kalman + chi phí ReID) | **82.4** | **84.6** | **80.3** | **88.6** | **88.3** | **843** | 1532 |

Chênh lệch HOTA trung bình từng video, khoảng tin cậy 95 % (bootstrap theo cặp): gnn_reid − B_tuned = +0.08
[−0.57, +0.72]; B_tuned_reid − gnn_reid = +1.30 [+0.65, +1.99], và +1.06 [+0.36, +1.76] khi GNN
cũng dùng sigma_a = 6. Vậy phần tăng đến từ ReID, không phải từ GNN.

- `w_reid = 0.5` chọn trên 12 video valid (thử 0.25, 0.5, 1.0, 2.0: HOTA 78.2, 78.3, 78.3, 77.5). Trên valid,
  `B_tuned_reid` và `gnn_reid` ngang nhau (78.3 và 78.5).
- 49 video test chỉ đến từ 3 trận, nên khoảng tin cậy thật rộng hơn con số ở trên.

**Hai điểm GNN tracker khác PitchTracker:**

- OCR nay chặn ghép khác đội như PitchTracker. Các số ở trên không đổi, vì lúc tracking chưa biết đội của cầu thủ.
- Tầng conf thấp vẫn xét mọi track còn thừa. Đã thử chỉ xét track vừa bám ở frame trước (`low_last_only: true`): HOTA valid
  của gnn_reid giảm từ 78.5 xuống 77.0, nên giữ như cũ.

**Vì sao nội suy làm IDSW giảm:** nội suy không đổi ID. Khi track bị hở vài frame, bước chấm có thể ghép nhãn đó với người
đứng gần (dưới 2.4 m), rồi ID cũ quay lại. Với B_tuned chưa bỏ box trùng, 801 trên 1867 lần đổi ID xảy ra lúc track cũ đang ở
khe ngắn; sau nội suy còn 8.
