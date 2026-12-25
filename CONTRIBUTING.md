# Quy tắc làm việc với repo

## 1. Branch

```
main        ← luôn chạy được, chỉ nhận merge qua PR. Tag mốc: v0.1 (step1 v2), ..., v1.0 (đóng băng, tuần 9)
 └─ <loại>/<task-id>-<mô-tả-ngắn>
```

| Loại | Dùng cho | Ví dụ |
|---|---|---|
| `feat/` | tính năng mới | `feat/3.4-pitch-kf`, `feat/4.2-torso-classifier` |
| `fix/` | sửa lỗi | `fix/2.4-homography-drift` |
| `exp/` | thử nghiệm, có thể không merge | `exp/3.8-grid-search` |
| `docs/` | tài liệu, báo cáo | `docs/8.4-methods` |
| `chore/` | cấu hình, CI, dependency | `chore/update-requirements` |

- `task-id` = ID trong sheet *Nhiệm vụ* (capstone2_plan.xlsx).
- Mỗi branch 1 việc, sống ≤ 1 tuần. Trước khi mở PR: `git pull --rebase origin main`.
- Không push thẳng lên `main` (bật branch protection trên GitHub: *Require a pull request*, *Require 1 approval*, *Require status checks: CI*).

## 2. Commit

Dạng `<loại>(<task-id>): <mô tả>` — tiếng Việt hoặc Anh đều được, ngắn, thì hiện tại.

```
feat(0.1): lưu detections parquet, bỏ crop
fix(2.4): reset H khi đổi shot
```

Không commit: video, `*.pt`, `outputs/`, notebook có output lớn (đã chặn trong `.gitignore`).

## 3. Pull Request

1. Mở PR vào `main`, điền template (task ID, đã test gì, ảnh/số liệu nếu có).
2. **Reviewer** (tối thiểu 1 approve):

   | Thay đổi ở | Reviewer bắt buộc |
   |---|---|
   | `src/soccer_tracking/types.py`, `io.py`, `docs/schema.md` (interface) | **C1 và C2** |
   | `tracking/` | C1 (+ M4 nếu ảnh hưởng metric) |
   | `homography/`, `step1_detect.py`, pipeline | C2 |
   | `team/`, detection / training | M3 |
   | `eval/` | M4 |
   | `analytics/`, `viz/` | M5 |
   | `docs/`, báo cáo | M6 |

3. CI (pytest + ruff) phải xanh.
4. Reviewer phản hồi trong **48 giờ**. Góp ý dạng: ❗ bắt buộc sửa / 💡 gợi ý.
5. Merge kiểu **Squash and merge**, xoá branch sau khi merge.

### Checklist reviewer

- [ ] Đúng phạm vi task, không sửa lan sang module khác
- [ ] Không đổi interface (`Detection`, `Track`, cột `tracks.csv`) mà không tăng `SCHEMA_VERSION` + cập nhật `docs/schema.md`
- [ ] Tham số mới nằm trong `configs/*.yaml`, không hard-code
- [ ] Có test hoặc lệnh/ảnh chứng minh đã chạy
- [ ] Không có file lớn, đường dẫn tuyệt đối máy cá nhân

## 4. Code style

- Python ≥ 3.10, type hints, docstring cho hàm public.
- `ruff check src tests` và `pytest` chạy sạch trước khi push.
- Toạ độ pixel và toạ độ mét luôn đặt tên rõ: `u, v` / `X_m, Y_m`.

## 5. Dữ liệu dùng chung

- Video, trọng số (`gsr_yolo11m_1280.pt`), GT: để trên Google Drive nhóm, tải về đúng cấu trúc trong `data/README.md`.
- Output dùng chung cho cả nhóm (vd `detections_final`) phải ghi rõ commit + config trong file `.meta.json` (step1 tự ghi).
