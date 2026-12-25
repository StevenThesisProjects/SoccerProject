"""Gán đội cho thủ môn theo VỊ TRÍ trên sân (Task 4.2, thay cho gán theo màu áo).

Màu áo thủ môn khác cả hai đội nên gán theo màu chỉ đúng 30–53 % (docs/pipeline/06_team_classifier.md). Quy tắc theo
vị trí: thủ môn đứng gần khung thành của đội mình, và trong cả clip đội đang phòng ngự (có thủ môn trong khung hình)
có các cầu thủ lùi về phía khung thành của họ hơn đội kia. Cụ thể:

    team_low  = đội có X trung bình NHỎ hơn (các cầu thủ, không tính thủ môn/trọng tài)
    team_high = đội còn lại
    thủ môn có X trung bình < tâm sân  ->  team_low,  ngược lại  ->  team_high

Chỉ gán khi hai đội cách nhau ≥ `min_gap` mét (nếu không, quy tắc không có căn cứ -> giữ -1).
Đánh giá trên nhãn SoccerNet-GSR (135 track thủ môn, valid + test, vị trí & đội từ nhãn): đúng 94.8 % toàn bộ;
96.2 % khi khoảng cách ≥ 2 m; 99.0 % khi ≥ 4 m (docs/pipeline/09_improvements.md). Với vị trí từ tracker, lỗi H lớn
(hàng chục mét) có thể lật kết quả => dùng sau cổng chất lượng H.
"""

from __future__ import annotations

import pandas as pd

from ..types import TEAM_UNKNOWN

GK_CLASS = 1            # id class thủ môn của detector (ball 0, goalkeeper 1, player 2, referee 3, other 4)
PLAYER_CLASS = 2


def assign_goalkeepers(tracks: pd.DataFrame, team_col: str = "team_id", track_col: str = "track_id",
                       x_col: str = "X_m", cls_col: str = "class_id", centre: float = 52.5, min_gap: float = 2.0,
                       min_frames: int = 25, gk_class: int = GK_CLASS,
                       player_class: int = PLAYER_CLASS) -> pd.DataFrame:
    """Trả bản sao của `tracks` với cột đội của các track thủ môn được gán theo vị trí (đã vote đội cầu thủ trước)."""
    out = tracks.copy()
    if cls_col not in out or x_col not in out:
        return out
    pl = out[(out[cls_col] == player_class) & out[team_col].isin([0, 1]) & out[x_col].notna()]
    gk = out[(out[cls_col] == gk_class) & out[x_col].notna()]
    if pl.empty or gk.empty:
        return out
    mx = pl.groupby(team_col)[x_col].mean()
    if len(mx) < 2 or float(mx.max() - mx.min()) < min_gap:
        return out
    low, high = int(mx.idxmin()), int(mx.idxmax())
    for tid, g in gk.groupby(track_col):
        if len(g) < min_frames:
            continue
        team = low if float(g[x_col].mean()) < centre else high
        m = (out[track_col] == tid) & (out[cls_col] == gk_class) & (out[team_col] == TEAM_UNKNOWN)
        out.loc[m, team_col] = team
    return out
