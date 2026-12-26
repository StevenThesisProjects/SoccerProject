"""MPNN phân loại cạnh kiểu Neural Solver (Brasó & Leal-Taixé, CVPR 2020) - Task 3.10.

Mỗi bước message passing (lặp `steps` lần, chia sẻ trọng số):
    e_ij  ← MLP_e([h_i, h_j, e_ij, e⁰_ij])                       cập nhật CẠNH
    m⁻_j  = mean_{i ∈ quá khứ(j)}  MLP_past([h_i, e_ij])           tin nhắn từ quá khứ
    m⁺_i  = mean_{j ∈ tương lai(i)} MLP_fut([h_j, e_ij])           tin nhắn từ tương lai
    h     ← h + MLP_n([m⁻, m⁺, h])                                 cập nhật NODE ("time-aware")
    logit_ij = MLP_cls(e_ij)
Loss tính trên logit của các bước cuối (giúp học dần, như Neural Solver).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import scatter


def mlp(i, h, o, dropout=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, o), nn.ReLU())


class EdgeMPN(nn.Module):
    def __init__(self, node_in: int, edge_in: int, hn: int = 48, he: int = 32, steps: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.steps = steps
        self.enc_n = mlp(node_in, hn, hn, dropout)
        self.enc_e = mlp(edge_in, he, he, dropout)
        self.edge_mlp = mlp(2 * hn + 2 * he, he * 2, he, dropout)
        self.past_mlp = mlp(hn + he, hn, hn, dropout)
        self.fut_mlp = mlp(hn + he, hn, hn, dropout)
        self.node_mlp = mlp(3 * hn, hn, hn, dropout)
        self.cls = nn.Sequential(nn.Linear(he, he), nn.ReLU(), nn.Linear(he, 1))

    def forward(self, x, edge_index, edge_attr) -> list[torch.Tensor]:
        src, dst = edge_index
        n = x.shape[0]
        h = self.enc_n(x)
        e0 = e = self.enc_e(edge_attr)
        logits = []
        for _ in range(self.steps):
            e = self.edge_mlp(torch.cat([h[src], h[dst], e, e0], dim=1))
            m_past = scatter(self.past_mlp(torch.cat([h[src], e], dim=1)), dst, dim=0, dim_size=n, reduce="mean")
            m_fut = scatter(self.fut_mlp(torch.cat([h[dst], e], dim=1)), src, dim=0, dim_size=n, reduce="mean")
            h = h + self.node_mlp(torch.cat([m_past, m_fut, h], dim=1))
            logits.append(self.cls(e).squeeze(-1))
        return logits


def focal_bce(logit, y, gamma: float = 2.0, pos_weight: float = 1.0):
    p = torch.sigmoid(logit)
    ce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none",
                                                        pos_weight=torch.tensor(pos_weight, device=logit.device))
    pt = torch.where(y > 0.5, p, 1 - p)
    return ((1 - pt) ** gamma * ce).mean()


def edge_loss(logits: list[torch.Tensor], y, kind: str = "bce", pos_weight: float = 1.0, last_k: int = 2):
    ls = logits[-last_k:]
    if kind == "focal":
        return sum(focal_bce(l_, y, 2.0, pos_weight) for l_ in ls) / len(ls)
    pw = torch.tensor(pos_weight, device=y.device)
    return sum(nn.functional.binary_cross_entropy_with_logits(l_, y, pos_weight=pw) for l_ in ls) / len(ls)


def save_checkpoint(path, model: EdgeMPN, graph_cfg: dict, model_cfg: dict, extra: dict | None = None):
    torch.save({"state_dict": model.state_dict(), "graph_cfg": graph_cfg, "model_cfg": model_cfg,
                **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = EdgeMPN(**ck["model_cfg"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck
