# P2 – Homography: ghi chú nghiên cứu & hướng dẫn

Owner: C2 · Hỗ trợ: M5 · Code: `src/soccer_tracking/homography/` · Config: `configs/homography.yaml`

Quy ước toàn dự án: **H ánh xạ pixel ảnh → mét trên sân** (image → pitch), `H` 3×3, chuẩn hoá `H[2,2] = 1`.

---

## 1. Lý thuyết (Task 2.1 – mục 1)

### 1.1 Homography

Mặt sân là một mặt phẳng. Ảnh của một mặt phẳng qua camera pinhole liên hệ với chính mặt phẳng đó bằng một phép biến đổi xạ ảnh 2D:

$$
\begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} \sim H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\qquad X = \frac{h_{11}u + h_{12}v + h_{13}}{h_{31}u + h_{32}v + h_{33}},\;
Y = \frac{h_{21}u + h_{22}v + h_{23}}{h_{31}u + h_{32}v + h_{33}}
$$

H có 9 phần tử nhưng chỉ 8 bậc tự do (xác định sai khác một hệ số tỉ lệ) → cần **≥ 4 cặp điểm**, và không có 3 điểm nào thẳng hàng.

Hệ quả quan trọng cho bài toán:

- **Chỉ đúng với điểm nằm trên mặt sân.** Vì vậy phải chiếu *foot point* (tâm cạnh đáy bbox), không chiếu tâm bbox. Bóng đang bay hay đầu cầu thủ chiếu ra sẽ sai.
- Camera broadcast gần như chỉ **xoay (pan/tilt) và zoom quanh một tâm quang cố định**. Khi đó, giữa 2 frame có một homography đúng cho **toàn bộ ảnh**, kể cả khán đài. Đây là cơ sở của phần GMC ở Task 2.4.

### 1.2 DLT (Direct Linear Transform)

Mỗi cặp $(u, v) \leftrightarrow (X, Y)$ cho 2 phương trình tuyến tính theo $\mathbf{h} = \mathrm{vec}(H)$:

$$
\begin{bmatrix}
-u & -v & -1 & 0 & 0 & 0 & Xu & Xv & X \\
0 & 0 & 0 & -u & -v & -1 & Yu & Yv & Y
\end{bmatrix}\mathbf{h} = 0
$$

Xếp N cặp điểm thành ma trận $A$ (kích thước 2N × 9). Nghiệm $\mathbf{h}$ là vector kỳ dị phải ứng với trị kỳ dị nhỏ nhất của $A$ (tính bằng SVD). Code cài tay: `geometry.dlt_homography`. Test `test_dlt_matches_cv2_and_roundtrip` kiểm tra nó khớp với `cv2.findHomography`.

### 1.3 Chuẩn hoá điểm (Hartley)

Pixel (cỡ 10³) và mét (cỡ 10¹) chênh nhau nhiều bậc độ lớn, khiến $A$ có điều kiện số rất xấu. Trước khi giải DLT, ta chuẩn hoá từng tập điểm:

1. Dời trọng tâm về gốc toạ độ.
2. Scale để khoảng cách trung bình tới gốc bằng $\sqrt{2}$.

Giải DLT trên điểm đã chuẩn hoá được $\tilde H$, rồi khử chuẩn hoá: $H = T_{dst}^{-1}\,\tilde H\,T_{src}$. Xem Hartley (1997) và `geometry.hartley_normalize`. Bản thân `cv2.findHomography` cũng chuẩn hoá nội bộ.

### 1.4 RANSAC

Mục đích: loại các cặp điểm sai, ví dụ click nhầm landmark hoặc match ORB sai. Mỗi vòng lặp:

1. Chọn ngẫu nhiên 4 cặp điểm, tính H.
2. Đếm số inlier (sai số < ngưỡng).
3. Giữ H có nhiều inlier nhất.

Cuối cùng giải lại least-squares trên toàn bộ inlier. Số vòng lặp cần để đạt độ tin cậy $p$ khi tỉ lệ outlier là $\varepsilon$:

$$
N = \frac{\log(1-p)}{\log\!\left(1-(1-\varepsilon)^4\right)}
$$

Ví dụ $p = 0.99$, $\varepsilon = 0.5$ cho $N \approx 72$.

- **Calibration (2.3):** ngưỡng tính bằng **mét** (`ransac_thresh_m: 1.0`), vì `dst` là toạ độ sân. Với đúng 4 điểm thì RANSAC không có tác dụng gì; nên click 6–12 điểm.
- **GMC (2.4):** ngưỡng tính bằng **pixel** (`ransac_px: 2.0`).

### 1.5 Cấu hình điểm suy biến (cần tránh khi click)

- 3 trong 4 điểm thẳng hàng, ví dụ cả 4 điểm đều nằm trên vạch giữa sân. `degeneracy_report` sẽ cảnh báo trường hợp này.
- Các điểm dồn vào một góc nhỏ: H đúng tại vùng đó nhưng sai số phóng to ở vùng xa.
- Nên trải điểm ra **cả 2 chiều** của khung hình, dùng cả vạch gần lẫn vạch xa.

---

## 2. Pitch template FIFA 105 × 68 m (Task 2.1 – mục 2, Task 2.2)

Kích thước theo IFAB *Laws of the Game – Law 1*. Trận quốc tế cho phép dài 100–110 m, rộng 64–75 m; FIFA khuyến nghị 105 × 68 m. Nếu biết kích thước thật của sân thì sửa `pitch.length/width` trong config.

| Thành phần | Kích thước |
|---|---|
| Vòng cấm (penalty area) | sâu 16.5 m, rộng 40.32 m |
| Khu cầu môn (goal area) | sâu 5.5 m, rộng 18.32 m |
| Chấm phạt đền | cách vạch biên ngang 11 m |
| Vòng tròn giữa sân, cung phạt đền | bán kính 9.15 m |
| Cung phạt góc | bán kính 1 m |
| Cầu môn | rộng 7.32 m |

**Hệ toạ độ:**

- Gốc (0, 0) là góc cờ phía xa camera, bên trái màn hình.
- X chạy theo chiều dài sân, từ 0 đến 105.
- Y chạy theo chiều rộng: 0 là đường biên phía xa, 68 là đường biên phía gần camera.

**37 landmark** (`PitchTemplate().landmarks`), đặt tên theo quy tắc `<loại>_<l|r>_<top|bottom>[_goal]`:

- `corner_tl/tr/bl/br`: 4 góc sân.
- `half_top`, `half_bottom`, `center`: hai đầu vạch giữa sân và tâm sân.
- `cc_top/bottom/left/right`: giao của vòng tròn giữa sân với vạch giữa (top/bottom), và hai điểm xa nhất theo trục X (left/right).
- `pa_*`: 4 góc vòng cấm. `*_goal` là góc nằm trên vạch biên ngang.
- `ga_*`: 4 góc khu cầu môn.
- `pspot_l/r`: chấm phạt đền.
- `arc_*`: giao của cung phạt đền với vạch vòng cấm.
- `post_*`: chân cột dọc.

Khi click, **ưu tiên giao điểm của 2 vạch thẳng** (góc vòng cấm, góc khu cầu môn, giao vạch giữa với biên). Các điểm `cc_left/right` và chấm phạt đền khó click chính xác.

Hàm vẽ (`pitch.py`):

- `Minimap.base()`: vẽ sân top-view.
- `Minimap.draw_points(img, XY, team_ids, labels)`: vẽ điểm.
- `Minimap.draw_trajectories(img, {id: XY})`: vẽ quỹ đạo, phần cũ mờ dần.
- `Minimap.warp_frame(frame, H)`: chiếu frame xuống top-view.
- `draw_template_on_frame(frame, H, grid_spacing=5)`: chiếu vạch sân và lưới 5 m ngược lên frame.

---

## 3. GMC và pitch keypoint detection (Task 2.1 – mục 3)

### 3.1 Ước lượng chuyển động camera giữa 2 frame

| Phương pháp | Ý tưởng | Ưu | Nhược |
|---|---|---|---|
| **ORB + RANSAC** (Rublee 2011) | Tìm keypoint FAST + mô tả nhị phân BRIEF, match bằng khoảng cách Hamming, rồi RANSAC tìm homography | Chịu được chuyển động lớn và zoom; dễ dùng | Cỏ ít texture nên keypoint dồn lên khán đài và biển quảng cáo; trên `test_video` có drift ~4 px sau 4 s |
| SIFT + RANSAC | Giống ORB, mô tả float | Chính xác hơn ORB | Chậm hơn |
| **Optical flow Lucas–Kanade** (Lucas & Kanade 1981; điểm Shi–Tomasi 1994) | Bám các điểm góc qua pyramid, kiểm tra xuôi–ngược, rồi RANSAC | Nhanh nhất; mượt khi chuyển động nhỏ | Hỏng khi cắt cảnh hoặc chuyển động rất nhanh |
| **ECC** (Evangelidis & Psarakis 2008) | Tối ưu trực tiếp độ tương quan cường độ ảnh | Chính xác, không cần keypoint | Chậm nhất; cần khởi tạo gần đúng |

BoT-SORT (Aharon 2022) dùng chính các kỹ thuật GMC này (ORB / ECC / sparse optical flow) để bù chuyển động camera trong tracker.

Có hai vùng phải che khỏi tập feature:

- **Cầu thủ, trọng tài, bóng:** chúng chuyển động riêng, không theo camera. Lấy bbox từ `detections_v2`.
- **Overlay tĩnh trên màn hình** (tỉ số, logo đài): chúng đứng yên trên màn hình nên kéo ước lượng về "không chuyển động". Khai báo trong `gmc.overlay_rects`.

### 3.2 Pitch keypoint / field registration (hướng tự động, tham khảo)

- Đọc lại chương 4 (homography) của Hartley & Zisserman (2004), *Multiple View Geometry*.
- Homayounfar et al. (CVPR 2017): định vị sân bằng mô hình cấu trúc sâu.
- Chen & Little (CVPRW 2019): sinh dữ liệu tổng hợp + mạng siamese tra cứu camera.
- Jiang et al. (WACV 2020): tối ưu theo sai số học được.
- Theiner & Ewerth, **TVCalib** (WACV 2023): calibration từ segment vạch sân.
- Gutiérrez-Pérez & Agudo, **No Bells Just Whistles** (CVPRW 2024): keypoint và vạch.
- SoccerNet Camera Calibration challenge: benchmark và dữ liệu.
- Roboflow `sports`: mô hình YOLOv8-pose 32 keypoint sân bóng, dùng được ngay làm baseline.

**Nhóm đã chọn:** NBJW fine-tune + GMC (mục 5.1) làm phương án chính. Calibration click tay + GMC vẫn giữ để đối chiếu; hai cách ghi cùng định dạng `H_per_frame.npy`.

### 3.3 Tinh chỉnh theo vạch trắng (đã cài, `lines.py`)

1. Trích mask vạch trắng: white top-hat trên kênh V, độ bão hoà thấp, nằm trong convex hull vùng cỏ, bỏ bbox cầu thủ.
2. Tính distance transform của mask.
3. Lấy mẫu template mỗi 0.5 m, chiếu bằng H, đo khoảng cách tới vạch gần nhất. **Median của khoảng cách này (line residual, px)** là chỉ số chất lượng H **không cần nhãn**.
4. `refine_with_lines` tối ưu 8 tham số H (least squares, loss Huber, coarse-to-fine 30 → 12 → 6 px) để giảm line residual.

Bước này được dùng ở hai chỗ:

- Sau khi click tay, để khử sai số click.
- Ở Task 2.4, để tự phát hiện drift và tái neo.

---

## 4. Code step2 cũ (Task 2.1 – mục 4)

**Chưa có trong thư mục dự án** (`quochuy/`): chỉ có `archive/step1_detect_v1.py`. Khi có file, rà theo checklist sau:

- [ ] H tính theo chiều nào (ảnh → sân hay ngược lại)? Đơn vị: mét hay pixel minimap?
- [ ] ORB có loại bbox cầu thủ và overlay khỏi feature không?
- [ ] Ghép chuyển động theo frame liền trước (sai số cộng dồn) hay theo keyframe?
- [ ] Có xử lý đổi shot không? Có cách nào phát hiện drift không?
- [ ] Ngưỡng RANSAC, số feature, ratio test.
- [ ] Lọc ngoài sân dùng ROI polygon trên pixel → thay bằng `in_pitch` theo mét (Task 2.5).

Những gì code mới kế thừa hoặc thay đổi so với hướng ORB + RANSAC cũ:

- Thêm che bbox cầu thủ.
- Ghép chuyển động theo keyframe thay vì frame liền trước.
- Tự tái neo dựa trên vạch trắng.
- Mặc định dùng LK (kết quả ở mục 6).

---

## 5. Hướng dẫn chạy

```bash
# (đã chạy step1 -> outputs/<clip>/step1/detections_v2.parquet)
V=data/videos/test_video.mp4

# 2.3 Calibration
python -m soccer_tracking.homography.calibrate init  --video $V             # tách shot -> H_shots.json
python -m soccer_tracking.homography.calibrate click --video $V --frame 0   # click >= 4 điểm (khuyên 6–12)
python -m soccer_tracking.homography.calibrate check --video $V             # ảnh kiểm tra lưới 5 m

# 2.4 H theo frame
python -m soccer_tracking.homography.dynamic --video $V                     # H_per_frame.npy/.json

# 2.5 Foot point -> mét + video kiểm tra
python -m soccer_tracking.homography.project --video $V --render            # detections_pitch.parquet

# 2.6 Đánh giá
python -m soccer_tracking.homography.evaluate annotate --video $V --n-frames 8 --annotator M5
python -m soccer_tracking.homography.evaluate run --video $V                # eval/*.csv, *.png
```

**Cửa sổ click:**

1. Click một landmark trên **minimap bên phải**.
2. Click vị trí tương ứng trên **frame bên trái**. Kính lúp ×4 hiện ở góc trên-trái frame.

Sau khi có ≥ 4 điểm, vạch template (màu tím) được vẽ đè lên frame theo thời gian thực, kèm sai số từng điểm theo mét. Phím tắt:

| Phím | Tác dụng |
|---|---|
| `u` | Bỏ điểm vừa click |
| `r` | Xoá hết điểm |
| `h` | Bật/tắt overlay |
| `Enter` | Lưu |
| `Esc` | Huỷ |

Máy không có màn hình: dùng `--points file.json`.

**Khi nào cần thêm anchor** (chạy `click --frame <t>` giữa shot):

- `H_per_frame.json` có nhiều frame `held` hoặc `lost`.
- Line residual vượt khoảng 4 px mà tự tái neo không xử lý được.
- Camera zoom mạnh.

Mỗi frame ăn theo anchor gần nhất trong cùng shot.

### 5.1 H tự động bằng NBJW + GMC (cách dùng trong hệ cuối)

Không cần click tay. NBJW hiệu chuẩn camera mỗi 5 frame, GMC nối các frame ở giữa, `nbjw.fuse` lấy trung vị các neo trong ±25 frame.

| | NBJW (No Bells Just Whistles, CVPRW 2024) |
|---|---|
| Mã nguồn | https://github.com/mguti97/No-Bells-Just-Whistles |
| Commit dùng | `bd993b31c2917096c23bb8aadf148314d17f8345` (25/10/2024) |
| Giấy phép | GPL-2.0. Mã NBJW **không** được chép vào repo này, chỉ clone về máy khi cài |
| Chỗ sửa | Một chỗ: `patch_numpy2` thay `np.cross` 2 chiều trong `utils/utils_keypoints.py`, vì numpy 2 không còn hỗ trợ |
| Trọng số | `SV_kp_ft`, `SV_lines_ft`: nhóm fine-tune từ trọng số gốc trên nhãn vạch sân của tập **train** SoccerNet-GSR (6 epoch, LR 1e-5), epoch chọn theo loss trên 12 video valid |

```bash
git clone https://github.com/mguti97/No-Bells-Just-Whistles third_party/nbjw
git -C third_party/nbjw checkout bd993b31c2917096c23bb8aadf148314d17f8345
pip install lsq-ellipse shapely
# đặt SV_kp_ft, SV_lines_ft (Google Drive của nhóm) vào data/models/nbjw/

python -m soccer_tracking.homography.auto --video data/videos/test_video.mp4     # H_per_frame.npy + H_auto.json
```

`H_auto.json` ghi cho từng frame nguồn của H (`per_frame_src`) và số neo NBJW đã dùng (`per_frame_anchors`). Frame không có GMC chỉ giữ H của neo gần nhất tối đa 2 frame (`auto.hold`), xa hơn thì để NaN.

Bước 6 (`scripts/video_heatmap.py`) làm cùng phép ghép này trong lúc quét video, nên khi chạy cả pipeline không cần gọi riêng lệnh trên.

### 5.2 Tham số nào được chọn trên tập nào

| Tham số | Chọn trên | Hệ cuối có dùng không |
|---|---|---|
| Fine-tune NBJW (có / không), epoch | valid (12 video) | Có |
| `auto.window`, số keypoint và sai số chiếu tối thiểu của NBJW | valid (các biến thể cho kết quả gần như nhau nên giữ mặc định) | Có |
| `auto.ground_only` (GMC chỉ lấy điểm trên cỏ) | SNGS-116/117/118, thuộc tập **test** | **Có.** Phải kiểm lại trên valid |
| `quality.max_line_m`, `quality.soft_line_m` (cổng chất lượng H) | SNGS-116/117/118, thuộc tập **test** | Không |
| `drift.auto_reanchor` | SNGS-116/117/118, thuộc tập **test** | Không (chỉ có ở cách click tay) |

---

## 6. Kết quả trên `test_video.mp4`

Video dài 218 frame (8.7 s), 1920×1080, camera pan sang phải về phía khung thành, chỉ có 1 shot.

**Calibration:** 12 điểm tại frame 0, sau đó refine theo vạch.

| | Giá trị |
|---|---|
| RMSE điểm click | 0.15 m (3.1 px) |
| Line residual | 0.5 px |

**So sánh phương pháp GMC:** line residual là median khoảng cách từ vạch template tới vạch thật, đo mỗi 5 frame, không cần nhãn.

| Cấu hình | Median (px) | P95 (px) | Max (px) | Thời gian |
|---|---|---|---|---|
| ORB, không tái neo | 1.39 | 3.43 | 3.98 | – |
| ORB + tự tái neo | 1.13 | 2.21 | 2.67 | 18.6 s |
| **LK (mặc định)** | 1.43 | **1.63** | **1.69** | **14.0 s** |
| ECC | 1.24 | 1.43 | 1.52 | 30.8 s |

**Sai số theo mét:** không báo cáo từ clip này, vì clip chưa có nhãn landmark do người gán. Sai số H của nhóm lấy từ nhãn SoccerNet-GSR (49 video test) ở PR bước 2: lệch trung vị 1.77 m khi chỉ dùng GMC và 0.40 m khi ghép NBJW với GMC.

Line residual trên clip này tăng dần từ 0.5 lên khoảng 2 px, tức là H của GMC có drift nhẹ.

**Foot point → mét:** 5 508 detection.

| | Kết quả |
|---|---|
| Có toạ độ | 100 % |
| Trong sân (margin 2 m) | 96.5 % |
| Bị lọc ra ngoài sân | 194 detection (người ngoài đường biên, bóng/khán giả gần biên) |

**Nghi vấn cần kiểm tra thêm:**

- Méo ống kính ở mép ảnh. Có thể bỏ landmark sát mép, hoặc dùng `cv2.undistort` nếu biết tham số camera.
- Ngưỡng `max_median_px = 4` có thể hạ xuống 2.5 nếu muốn tái neo thường xuyên hơn.
- Cần chạy ablation trên ≥ 3 clip trước khi chốt phương pháp GMC mặc định.

## Tài liệu tham khảo

- Hartley R., Zisserman A. *Multiple View Geometry in Computer Vision*, 2nd ed., 2004.
- Hartley R. "In defense of the eight-point algorithm", IEEE TPAMI, 1997.
- Fischler M., Bolles R. "Random sample consensus", Comm. ACM, 1981.
- Rublee E. et al. "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
- Lucas B., Kanade T. "An iterative image registration technique…", IJCAI 1981.
- Shi J., Tomasi C. "Good features to track", CVPR 1994.
- Evangelidis G., Psarakis E. "Parametric image alignment using enhanced correlation coefficient maximization", IEEE TPAMI, 2008.
- Aharon N. et al. "BoT-SORT: Robust associations multi-pedestrian tracking", arXiv 2022.
- Homayounfar N. et al. "Sports field localization via deep structured models", CVPR 2017.
- Chen J., Little J. "Sports camera calibration via synthetic data", CVPRW 2019.
- Jiang W. et al. "Optimizing through learned errors for accurate sports field registration", WACV 2020.
- Theiner J., Ewerth R. "TVCalib: Camera calibration for sports field registration in soccer", WACV 2023.
- Gutiérrez-Pérez M., Agudo A. "No Bells Just Whistles: Sports field registration by leveraging geometric properties", CVPRW 2024.
- IFAB. *Laws of the Game*, Law 1 – The Field of Play.
