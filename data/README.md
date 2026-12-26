# data/ (không commit — tải từ Google Drive nhóm)

```
data/
  videos/   clip01.mp4, clip02.mp4 ...   (tên clip = tên dùng trong outputs/)
  models/   gsr_yolo11m_1280.pt   (YOLO11m fine-tune trên SoccerNet-GSR, ảnh 1280; detector mặc định)
  gt/       <clip>/gt.txt  (MOT 1.1, Task 7.2)
  frames/   ảnh trích để label (Task 1.1)
```

Danh sách clip, split train/val/test và ghi chú bản quyền: xem Task 0.4.

**Trọng số detector:** [gsr_yolo11m_1280.pt trên Google Drive](https://drive.google.com/file/d/1ssl6kdingg_V84k-fhmMWr8BbNv-16BL/view) (41 MB). Cần quyền truy cập, liên hệ nhóm.
