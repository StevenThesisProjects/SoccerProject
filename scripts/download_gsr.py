"""Tải SoccerNet-GSR (gamestate-2024) về data/SoccerNetGS.

    python scripts/download_gsr.py                       # valid + test (đủ để đánh giá)
    python scripts/download_gsr.py --splits train        # thêm train (cần để train GNN trên dữ liệu thật)
    python scripts/download_gsr.py --splits train valid test

Sau khi tải, giải nén các file .zip thành data/SoccerNetGS/<split>/SNGS-xxx/ (xem docs/reference/soccernet_gsr.md).
Dữ liệu theo điều khoản SoccerNet (NDA): không commit, không phân phối lại.
"""

import argparse

from SoccerNet.Downloader import SoccerNetDownloader as SNdl

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["train", "valid", "test", "challenge"])
a = ap.parse_args()
d = SNdl(LocalDirectory="data/SoccerNetGS")
d.downloadDataTask(task="gamestate-2024", split=a.splits)
