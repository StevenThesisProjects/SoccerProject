"""ReID cầu thủ: đặc trưng ngoại hình để nối lại cùng một người sau khi họ ra khỏi khung hình rồi quay lại.

Quy trình (chạy từ gốc repo):
    1. python -m soccer_tracking.reid.crops   --data data/SoccerNetGS --split train valid --out outputs/reid/crops
    2. python -m soccer_tracking.reid.train   --crops outputs/reid/crops --out outputs/reid/reid_r50_v1
    3. python -m soccer_tracking.reid.extract --data data/SoccerNetGS --seqs outputs/soccernet_test/kp_test/seqs/test \
           --model outputs/reid/reid_r50_v1/best.pt          -> reid.npy trong mỗi thư mục seq
    4. python -m soccer_tracking.gsr.merge    --out outputs/soccernet_test/kp_test --split test --tracker gnn_real
       (nối tracklet dài hạn bằng ReID), hoặc train lại GNN với `--use-reid` (gnn/train.py)

Vì sao tự train: ReID có sẵn (Market1501/MSMT17) học trên người đi đường, không phân biệt được 10 cầu thủ mặc cùng áo;
mô hình train trên chính SoccerNet-GSR (57 video train, ID nhãn giữ nguyên khi cầu thủ quay lại) học đúng việc đó.
Kiến trúc kiểu "Bag of Tricks" (Luo et al., CVPR-W 2019): ResNet50 ImageNet, last stride 1, BNNeck, ID loss + triplet.
"""
