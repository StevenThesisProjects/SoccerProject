"""Làm mượt đội theo track (Task 4.4): vote đa số, một track không đổi đội giữa chừng."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import TEAM_REFEREE, TEAM_UNKNOWN


def vote_by_track(track_ids, teams, min_votes: int = 1, min_share: float = 0.0) -> np.ndarray:
    """Mỗi track lấy đội xuất hiện nhiều nhất trong các quan sát ĐÃ XÁC ĐỊNH (0/1/2); gán cho mọi quan sát của track.

    - track không có phiếu hợp lệ (< min_votes) hoặc đội thắng chiếm < min_share phiếu -> -1.
    - track_id < 0 (chưa gán track) giữ nguyên.
    """
    tid = np.asarray(track_ids)
    t = np.asarray(teams)
    out = t.copy()
    df = pd.DataFrame({"tid": tid, "t": t})
    known = df[(df.t != TEAM_UNKNOWN) & (df.tid >= 0)]
    if known.empty:
        return out
    cnt = known.groupby(["tid", "t"]).size().unstack(fill_value=0)
    best = cnt.idxmax(axis=1)
    share = cnt.max(axis=1) / cnt.sum(axis=1)
    n = cnt.sum(axis=1)
    win = best.where((n >= min_votes) & (share >= min_share), TEAM_UNKNOWN)
    m = df.tid >= 0
    out[m.to_numpy()] = df.tid[m].map(win).fillna(TEAM_UNKNOWN).to_numpy().astype(t.dtype)
    return out


def switches_per_track(track_ids, frames, teams) -> pd.DataFrame:
    """Số lần đổi đội (0<->1) trong mỗi track, theo thứ tự frame - chỉ số kiểm tra "không đổi đội giữa chừng"."""
    df = pd.DataFrame({"tid": track_ids, "f": frames, "t": teams}).sort_values(["tid", "f"])
    df = df[df.t.isin([0, 1])]
    g = df.groupby("tid").t.apply(lambda s: int((s.diff().abs() > 0).sum()))
    return g.rename("switches").reset_index()


def smooth_tracks_df(tracks: pd.DataFrame, team_col: str = "team", track_col: str = "id", **kw) -> pd.DataFrame:
    """Áp vote_by_track lên bảng tracks.csv của tracker (cột id, team)."""
    out = tracks.copy()
    keep = out[team_col].to_numpy() == TEAM_REFEREE
    out[team_col] = vote_by_track(out[track_col].to_numpy(), out[team_col].to_numpy(), **kw)
    out.loc[keep, team_col] = TEAM_REFEREE                 # dòng class trọng tài luôn là trọng tài
    return out
