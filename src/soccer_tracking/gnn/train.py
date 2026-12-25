"""Train/validate GNN phân loại cạnh (Task 3.11). Chạy được trên CPU; Kaggle GPU tự dùng cuda.

    # pretrain trên dữ liệu mô phỏng / dataset công khai đã convert
    python -m soccer_tracking.gnn.train --train outputs/sim/train --val outputs/sim/val --out outputs/gnn/gnn_synth_v1
    # fine-tune trên clip của nhóm (có GT), khởi tạo từ checkpoint pretrain
    python -m soccer_tracking.gnn.train --train data/seqs/team/train --val data/seqs/team/val \
        --init outputs/gnn/gnn_synth_v1/best.pt --epochs 15 --lr 3e-4 --out outputs/gnn/gnn_team_ft
    # ablation feature
    python -m soccer_tracking.gnn.train ... --no-bev      # bỏ toạ độ sân
    python -m soccer_tracking.gnn.train ... --no-app      # bỏ màu áo
    python -m soccer_tracking.gnn.train ... --use-reid    # thêm ReID (cần reid.npy trong mỗi seq: reid/extract.py)

Đầu ra: <out>/best.pt, last.pt, log.csv, metrics.json (edge F1/AUC/precision/recall trên val).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..datasets.seq import load_seq, seq_dirs
from .graph import GraphConfig, window_graphs
from .model import EdgeMPN, edge_loss, load_checkpoint, save_checkpoint


def build_dataset(roots, gcfg: GraphConfig, stride: int) -> list:
    graphs = []
    for d in seq_dirs(roots):
        s = load_seq(d)
        if s.gt is None:
            print(f"⚠️  {d} không có gt.txt -> bỏ qua")
            continue
        c = GraphConfig(**{**asdict(gcfg), "img_w": s.info.get("width", 1920), "img_h": s.info.get("height", 1080),
                           "fps": s.fps})
        if gcfg.use_reid and s.reid_by_frame is None:
            print(f"⚠️  {d.name}: thiếu reid.npy -> ReID = 0 (chạy reid/extract.py trước)")
        if s.H is None and gcfg.use_bev:
            print(f"ℹ️  {d.name}: không có H -> node/edge không có toạ độ sân")
        g = window_graphs(s, c, stride)
        graphs += g
        print(f"   {d.name}: {len(g)} graph")
    return graphs


@torch.no_grad()
def evaluate(model, loader, device, thr: float = 0.5) -> dict:
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    model.eval()
    ys, ps = [], []
    for b in loader:
        b = b.to(device)
        ps.append(torch.sigmoid(model(b.x, b.edge_index, b.edge_attr)[-1]).cpu().numpy())
        ys.append(b.y.cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    yh = (p >= thr).astype(int)
    return {"f1": float(f1_score(y, yh)), "precision": float(precision_score(y, yh, zero_division=0)),
            "recall": float(recall_score(y, yh)), "auc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p)), "pos_rate": float(y.mean()), "n_edges": int(len(y))}


def main(argv=None):
    from torch_geometric.loader import DataLoader

    ap = argparse.ArgumentParser(description="Task 3.11 - train GNN edge classifier")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="checkpoint để fine-tune")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--k-neighbors", type=int, default=3)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--loss", choices=["bce", "focal"], default="bce")
    ap.add_argument("--no-bev", action="store_true")
    ap.add_argument("--no-app", action="store_true")
    ap.add_argument("--no-vel", action="store_true")
    ap.add_argument("--use-team", action="store_true")
    ap.add_argument("--use-reid", action="store_true", help="ReID làm đặc trưng node + cạnh (cần reid.npy)")
    ap.add_argument("--reid-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.init:
        _, ck = load_checkpoint(a.init)
        gcfg = GraphConfig(**ck["graph_cfg"])
        mcfg = ck["model_cfg"]
    else:
        gcfg = GraphConfig(window=a.window, k_neighbors=a.k_neighbors, use_bev=not a.no_bev, use_app=not a.no_app,
                           use_vel=not a.no_vel, use_team=a.use_team, use_reid=a.use_reid, reid_dim=a.reid_dim)
        mcfg = dict(node_in=gcfg.node_dim(), edge_in=gcfg.edge_dim(), hn=a.hidden, he=32, steps=a.steps)
    print(f"device={device} graph_cfg={asdict(gcfg)}")
    t0 = time.time()
    tr, va = build_dataset(a.train, gcfg, a.stride), build_dataset(a.val, gcfg, a.stride * 2)
    pos = float(np.mean(np.concatenate([g.y.numpy() for g in tr])))
    pos_weight = float(np.clip((1 - pos) / max(pos, 1e-6), 1.0, 20.0))
    print(f"train graphs {len(tr)}, val graphs {len(va)}, tỉ lệ cạnh dương {pos:.3f} -> pos_weight {pos_weight:.2f} "
          f"({time.time() - t0:.0f}s)")
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True)
    vl = DataLoader(va, batch_size=a.batch)
    model = EdgeMPN(**mcfg).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "log.csv"
    log.write_text("epoch,train_loss,val_f1,val_auc,val_ap,val_precision,val_recall,sec\n", encoding="utf-8")
    best = -1.0
    for ep in range(1, a.epochs + 1):
        model.train()
        t1, losses = time.time(), []
        for b in tl:
            b = b.to(device)
            loss = edge_loss(model(b.x, b.edge_index, b.edge_attr), b.y, a.loss, pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        m = evaluate(model, vl, device)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{ep},{np.mean(losses):.4f},{m['f1']:.4f},{m['auc']:.4f},{m['ap']:.4f},{m['precision']:.4f},"
                    f"{m['recall']:.4f},{time.time() - t1:.1f}\n")
        print(f"ep {ep:02d} loss {np.mean(losses):.4f} | val F1 {m['f1']:.4f} AUC {m['auc']:.4f} "
              f"AP {m['ap']:.4f} P {m['precision']:.3f} R {m['recall']:.3f}")
        extra = {"epoch": ep, "val": m, "args": {k: str(v) for k, v in vars(a).items()}}
        save_checkpoint(a.out / "last.pt", model, asdict(gcfg), mcfg, extra)
        if m["f1"] > best:
            best = m["f1"]
            save_checkpoint(a.out / "best.pt", model, asdict(gcfg), mcfg, extra)
            (a.out / "metrics.json").write_text(json.dumps({"best_epoch": ep, **m}, indent=2), encoding="utf-8")
    print(f"✅ best val F1 {best:.4f} -> {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
