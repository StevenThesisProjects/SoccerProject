# ReID cho GNN để làm heatmap từng cầu thủ

19/10/2026. Code nằm trong repo (`src/soccer_tracking/reid/`, `tracking/merge.py`, `gsr/merge.py`). Tài liệu viết trước khi train nên phần lý do thiết kế còn dùng được; kết quả thật ghi ở mục 6. Các script `.ps1` ở mục 5 là script cục bộ, không nằm trong repo; lệnh tương đương là `python -m soccer_tracking.reid.crops`, `.train`, `.extract`.

## 1. Vấn đề cần giải quyết

Heatmap của một cầu thủ chỉ đúng khi cả trận người đó giữ một ID. Hiện tại không giữ được (số trong [so_lieu_bao_cao.md](../report/so_lieu_bao_cao.md)):

- Có 55.8 % danh tính trong nhãn ra khỏi khung hình hơn 1 s rồi quay lại.
- Khi quay lại, tracker cấp ID mới. Vì vậy một ID chỉ phủ khoảng 79 % thời gian của cầu thủ trong clip 30 s, và trên video 90 phút còn ít hơn nhiều.

Có hai lý do GNN hiện tại không tự sửa được việc này:

1. **Cửa sổ đồ thị quá ngắn.** Đồ thị chỉ nhìn `window` = 10 frame (0.4 s), và track bị xoá sau `max_age` = 30 frame (1.2 s). Cầu thủ quay lại sau 3 giây thì đã không còn cạnh nào nối tới track cũ. Thêm ReID vào trong cửa sổ 0.4 s chỉ giảm nhầm ID khi hai người chen nhau, không nối lại được người quay lại.
2. **Lúc test GNN không có đặc trưng ngoại hình.** `gnn_real` được train có histogram màu áo (`appearance.npy`), nhưng các bộ test `gmc_test` và `kp_test` không có file này. Vì vậy con số 78.4 là GNN chạy với histogram đều, tức là mù màu áo. Phát hiện này có từ khi đọc code; chưa đo xem nó ảnh hưởng bao nhiêu.

Vì vậy tôi làm hai phần. Phần chính là nối tracklet dài hạn bằng ReID, chạy sau tracker. Phần phụ là thêm ReID vào GNN, giống cách paper hockey làm.

## 2. Chọn mô hình ReID

| Lựa chọn | Vì sao không / có |
|---|---|
| OSNet có sẵn (Market1501 / MSMT17), paper hockey dùng OSNet 512 chiều | Mô hình học trên người đi đường, nên không phân biệt được 10 người mặc cùng áo. Trọng số chỉ có trên Google Drive, script tự tải không ổn định. |
| PRTReid của baseline SoccerNet-GSR (Zenodo, 396 MB, train trên SoccerNet ReID) | Hợp miền bóng đá. Đổi lại phải cài thêm hai thư viện từ git và backbone HRNet, giấy phép code là Hippocratic. Để dành làm phương án so sánh. |
| **Tự train trên chính SoccerNet-GSR (đã chọn)** | Nhãn GSR giữ nguyên track_id khi cầu thủ quay lại, nên 57 video train có sẵn đúng loại cặp ảnh cần học. Chỉ cần trọng số ImageNet của torchvision (tải ổn định). Không thêm thư viện mới. |

Mô hình theo kiểu "Bag of Tricks" (Luo và cộng sự, CVPR-W 2019):

- **Kiến trúc:** ResNet50 ImageNet với last stride 1, giảm xuống 128 chiều rồi qua BNNeck.
- **Loss:** cross-entropy với label smoothing, cộng triplet batch-hard.
- **Cách lấy batch:** mỗi batch có 4 video × 8 cầu thủ × 4 ảnh. Các cầu thủ trong một batch lấy cùng video, nên âm tính khó là đồng đội mặc cùng áo, đúng loại cặp mà tracker hay nhầm.

**Cách đo:** trên valid, query là một ảnh; ảnh cần tìm là ảnh của cùng cầu thủ ở cách đó ≥ 2 s trong cùng video. Báo mAP và rank-1. Bản "khó" chỉ giữ ứng viên cùng đội. Histogram màu (đặc trưng GNN đang dùng) được đo cùng cách để so sánh.

## 3. Nối tracklet dài hạn (`tracking/merge.py`)

Bước này chạy sau tracker, trên toàn video. Các tracklet được gộp dần, mỗi lần gộp hai cụm có ReID trung bình giống nhau nhất. Hai cụm chỉ được gộp khi thoả cả bốn điều kiện:

- không trùng thời gian;
- đi kịp: khoảng cách giữa điểm cuối đoạn trước và điểm đầu đoạn sau ≤ 8 m/s·Δt + 5 m;
- cùng vai trò, và cùng đội nếu đã biết đội;
- cosine ≥ ngưỡng.

Ngưỡng được chọn trên 12 video valid có H `kp`, rồi chỉ báo cáo ngưỡng đó trên test. Bản nối bằng histogram màu được chạy cùng để tách phần lợi của ReID khỏi phần lợi của việc nối.

## 4. ReID trong GNN

Cờ `--use-reid` thêm ReID vào GNN theo hai cách, giống paper hockey:

- **Node:** thêm vector ReID 128 chiều.
- **Cạnh:** thêm khoảng cách cosine giữa hai node.

Checkpoint cũ không bị ảnh hưởng. Tracker mới tên là `gnn_reid`.

## 5. Chạy trên máy (sau khi chạy xong YOLO)

Mỗi script có chế độ `-Quick` để thử trong vài phút, và chạy lại được khi bị ngắt.

| Bước | Script | Làm gì |
|---|---|---|
| 1 | `1_crops_and_train.ps1` | Cắt khoảng 170 nghìn ảnh cầu thủ (train + valid), rồi train ReID 30 epoch. |
| 2 | `2_extract.ps1` | Tạo H `kp` cho 12 video valid, rồi tính `reid.npy` (và histogram màu nếu thiếu) cho valid, test và dữ liệu train GNN. |
| 3 | `3_merge_eval.ps1` | Chọn ngưỡng nối trên valid, rồi đo trên 49 video test: HOTA, IDF1 và độ chính xác heatmap từng cầu thủ. |
| 4 | `4_train_gnn_reid.ps1` | Train lại GNN có ReID trên GPU của máy, rồi đo như bước 3. |

**Kết quả cần gửi lại:** `outputs/reid/reid_r50_v1/metrics.json` và `baseline_hist.json`, cùng `outputs/soccernet_test/kp_reid_test/results/` (`summary_test.csv`, `heatmap_test.csv`).

## 6. Kết quả và giới hạn

- Ngưỡng nối 0.6 chọn trên 12 video valid. ReID v1 dùng trong hệ thống cuối; v2 chỉ tăng valid HOTA 78.5 lên 78.8 nên không dùng và không chạy test.
- Phần nối tracklet chỉ dùng được khi ReID phân biệt được đồng đội. Nếu mAP "cùng đội" thấp thì nối sai sẽ làm heatmap tệ hơn. Ngưỡng chọn trên valid là chỗ kiểm soát việc này.
- Nếu train GNN trên máy thiếu RAM: giữ `-Stride 10`, hoặc đóng gói lại `gnn_kaggle\work` (đã có `reid.npy`) để train trên Kaggle như lần trước.
