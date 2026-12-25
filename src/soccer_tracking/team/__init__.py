"""P4 - Team classifier (Task 4.1-4.5): phân đội bằng màu áo, không cần nhãn huấn luyện.

    features.py    cắt 1/3 trên thân, mask cỏ, đặc trưng HSV / CIELAB (mean, histogram)
    cluster.py     K-means và GMM (numpy thuần, không cần scikit-learn)
    classifier.py  TeamClassifier: fit theo clip -> team_id 0/1, trọng tài 2, không xác định -1; predict(crop)
    smooth.py      vote đa số theo track (không đổi đội giữa chừng)
    gsr.py         chạy trên sequence SoccerNet-GSR + sinh det_team.npy cho tracker
    evaluate.py    đánh giá accuracy / confusion matrix / phân tích lỗi bằng nhãn `team` của SoccerNet-GSR
    render.py      video kiểm tra (màu khung theo đội)

Mặc định mọi output thử nghiệm nằm trong `outputs/team_test/` (xoá cả thư mục là xong).
Mô tả: docs/pipeline/06_team_classifier.md
"""

DEFAULT_OUT = "outputs/team_test"
