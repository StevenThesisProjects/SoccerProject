"""P5 - Analytics & Heatmap (Task 5.1-5.5): từ tracks (X_m, Y_m trên sân) ra quỹ đạo, heatmap,
video minimap. (Tốc độ / quãng đường đã bỏ 04/11/2026: phạm vi chỉ làm heatmap.)

    signal.py      Savitzky-Golay (numpy thuần), nội suy khe hở, tách đoạn liên tục
    trajectory.py  tracks.csv (+ đội từ P4) -> quỹ đạo chuẩn {player_id, team, frame, X_m, Y_m}, làm mịn nhẹ; CSV/JSON
    heatmap.py     histogram 2D + Gaussian (KDE) trên pitch template -> .jpg theo cầu thủ / đội
    video.py       video gốc + khung + ID + đội + minimap ở góc -> mp4 (demo)
    run.py         CLI chạy tất cả; mặc định ghi vào outputs/analytics_test/<clip>/

Mô tả: docs/pipeline/07_analytics.md. Hệ toạ độ mét: docs/schema.md (X dọc sân 0-105, Y ngang 0-68).
"""

DEFAULT_OUT = "outputs/analytics_test"
