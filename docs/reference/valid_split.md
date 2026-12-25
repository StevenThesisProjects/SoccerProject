# Tập valid dùng để chọn tham số

Mọi ngưỡng của hệ thống (detector, ngưỡng nối ReID, khe nội suy, tracker, bỏ box trùng, chia đội) được so trên cùng **12 video** của tập `valid` SoccerNet-GSR:

`SNGS-021, 022, 023, 024, 025, 026, 027, 028, 029, 030, 031, 032`

**Cách chọn:** lấy 12 video đầu theo số thứ tự, không chọn theo kết quả. Mỗi video dài 30 giây, 750 frame.

**Hạn chế:** cả 12 video đều cắt từ **một trận** (`game_id` 2 trong `Labels-GameState.json`), nên cùng sân, cùng màu áo và cùng góc máy.

| Tập | Số video | Số trận | Video theo trận (`game_id`: số video) |
|---|---|---|---|
| valid đầy đủ | 58 | 3 | 2: 18 · 3: 21 · 5: 19 |
| valid dùng để chọn tham số | 12 | 1 | 2: 12 |
| test | 49 | 3 | 7: 16 · 8: 19 · 11: 14 |

Vì vậy mức tăng đo trên 12 video này có thể không giữ được trên test. Ví dụ: `gnn_reid` hơn `B_tuned` 2.5 HOTA trên valid nhưng chỉ hơn 0.06 trên test.

Riêng việc chọn epoch khi train detector dùng ảnh của cả 58 video valid.
