"""Đánh giá trên SoccerNet Game State Reconstruction (SoccerNet-GSR) - quy trình 3 bước.

    # Bước 1 - chuẩn bị: Labels-GameState.json -> sequence chuẩn (detections, H theo frame, gt.txt)
    python -m soccer_tracking.gsr.prepare --data data/SoccerNetGS --split valid --det-source gt --h-mode gt
    # Bước 2 - chạy tracker + xuất predictions đúng định dạng nộp bài SoccerNet
    python -m soccer_tracking.gsr.track --split valid --tracker sort B_pitch D_pitch_team_oc D_tuned
    # Bước 3 - chấm điểm bằng sn-trackeval: GS-HOTA trên mặt sân (+ HOTA ảnh)
    python -m soccer_tracking.gsr.evaluate --data data/SoccerNetGS --split valid

Mặc định mọi output nằm trong outputs/soccernet_test/ (xem docs/reference/soccernet_gsr.md).
Toạ độ sân SoccerNet: gốc ở TÂM sân (x ∈ [-52.5, 52.5], y ∈ [-34, 34]); toạ độ của dự án: gốc góc trên-trái
(X ∈ [0, 105], Y ∈ [0, 68]) -> chỉ tịnh tiến, xem `format.sn_to_ours` / `format.ours_to_sn`.
"""

DEFAULT_OUT = "outputs/soccernet_test"
