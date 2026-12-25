"""ReID v2 kiểu PRTReID (Mansourian et al., MMSports'23): một backbone, ba nhiệm vụ học cùng lúc.

    python -m soccer_tracking.reid.train_mt --crops outputs/reid/crops --out outputs/reid/reid_r50_v2

Giống v1 (reid/train.py: ResNet50 BoT, batch V video × P danh tính × K ảnh, CE + batch-hard triplet cho ReID), thêm:
- **Đội**: đầu `team_head` (từ đặc trưng 2048 chiều đã pool) ra vector `team_dim` chiều, train bằng triplet loss
  chỉ trong CÙNG video (dương = cùng đội trái/phải của video đó, âm = đội kia). Nhãn đội là theo video nên không có
  "đội 0" chung giữa các video; lúc dùng, K-means 2 cụm trên vector đội trong từng video (như PRTReID).
- **Vai trò**: đầu `role_head` phân loại player / goalkeeper / referee bằng focal loss (thủ môn, trọng tài ít mẫu).
Loss = CE_id + triplet_id + w_team · triplet_team + w_role · focal_role.

Đánh giá trên valid mỗi `eval_every` epoch: mAP ReID (cùng giao thức v1, có bản "cùng đội"), độ chính xác chia đội
(K-means 2 trên vector đội trong từng video, so với nhãn trái/phải) và độ chính xác vai trò.
best.pt chọn theo mAP cùng đội (như v1). Checkpoint đọc được bằng reid.model.load_reid (cờ cfg["multitask"]),
nên reid/extract.py dùng được ngay: `--name reid_v2.npy` cho vector ReID, `--team-name team_emb.npy` cho vector đội.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import INPUT_HW, MTReIDNet, save_reid
from .train import CropDataset, VideoPKSampler, batch_hard_triplet, eval_subset, load_index, retrieval_metrics

ROLES = ("player", "goalkeeper", "referee")


class MTDataset(CropDataset):
    def __init__(self, files, labels, team, role, train: bool):
        super().__init__(files, labels, train)
        self.team, self.role = np.asarray(team), np.asarray(role)

    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, y, int(self.team[i]), int(self.role[i])


def team_labels(df: pd.DataFrame) -> np.ndarray:
    """Nhãn đội toàn cục = (video, trái/phải) -> số; -1 nếu không có đội (trọng tài, thiếu nhãn)."""
    t = df.team.astype(str).str.lower()
    ok = t.isin(["left", "right"]) & df.role.isin(["player", "goalkeeper"])
    key = (df.seq + "_" + t).where(ok)
    codes = {k: i for i, k in enumerate(sorted(key.dropna().unique()))}
    return key.map(codes).fillna(-1).astype(int).to_numpy()


def team_triplet(emb: torch.Tensor, team: torch.Tensor, seq: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Batch-hard triplet trên vector đội, chỉ so các ảnh trong cùng video (đội chỉ có nghĩa trong một video)."""
    ok = team >= 0
    if ok.sum() < 4:
        return emb.sum() * 0
    e, t, s = emb[ok], team[ok], seq[ok]
    d = torch.cdist(e, e)
    same_v = s[:, None] == s[None, :]
    pos = same_v & (t[:, None] == t[None, :])
    neg = same_v & (t[:, None] != t[None, :])
    has = pos.sum(1).gt(1) & neg.any(1)
    if not has.any():
        return emb.sum() * 0
    hp = (d * pos.float()).max(1).values
    hn = (d + (~neg).float() * 1e6).min(1).values
    return nn.functional.relu(hp - hn + margin)[has].mean()


def focal(logit: torch.Tensor, y: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    ok = y >= 0
    if not ok.any():
        return logit.sum() * 0
    lp = nn.functional.log_softmax(logit[ok], 1).gather(1, y[ok, None]).squeeze(1)
    return (-(1 - lp.exp()) ** gamma * lp).mean()


def _kmeans2(X: np.ndarray, it: int = 30) -> np.ndarray:
    C = X[[0, np.argmax(((X - X[0]) ** 2).sum(1))]]
    for _ in range(it):
        L = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C2 = np.array([X[L == c].mean(0) if (L == c).any() else C[c] for c in (0, 1)])
        if np.allclose(C2, C):
            break
        C = C2
    return L


@torch.no_grad()
def embed_mt(model, files, device, half: bool, batch: int = 256):
    import cv2

    from .model import preprocess
    E, T, R = [], [], []
    for i in range(0, len(files), batch):
        x = preprocess([cv2.imread(f) for f in files[i:i + batch]]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
            e, t, r = model.embed_all(x)
        E.append(e.float().cpu().numpy())
        T.append(t.float().cpu().numpy())
        R.append(r.float().cpu().numpy())
    return np.concatenate(E), np.concatenate(T), np.concatenate(R)


def evaluate_mt(model, df: pd.DataFrame, device, half: bool, min_gap: int) -> dict:
    model.eval()
    E, T, R = embed_mt(model, list(df.file), device, half)
    out = {"all": retrieval_metrics(E, df, min_gap), "same_team": retrieval_metrics(E, df, min_gap, True)}
    t = df.team.astype(str).str.lower().to_numpy()
    accs, ws = [], []
    for _, g in df.reset_index(drop=True).groupby("seq"):
        idx = g.index.to_numpy()
        m = idx[np.isin(t[idx], ["left", "right"]) & g.role.isin(["player", "goalkeeper"]).to_numpy()]
        if len(m) < 10:
            continue
        L = _kmeans2(T[m])
        y = (t[m] == "left").astype(int)
        acc = (L == y).mean()
        accs.append(max(acc, 1 - acc))
        ws.append(len(m))
    out["team_acc"] = float(np.average(accs, weights=ws)) if accs else float("nan")
    role = df.role.map({r: i for i, r in enumerate(ROLES)}).fillna(-1).astype(int).to_numpy()
    ok = role >= 0
    out["role_acc"] = float((R[ok].argmax(1) == role[ok]).mean()) if ok.any() else float("nan")
    pr = R[ok].argmax(1)
    out["role_recall"] = {r: float((pr[role[ok] == i] == i).mean()) if (role[ok] == i).any() else float("nan")
                          for i, r in enumerate(ROLES)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="ReID v2 đa nhiệm (ReID + đội + vai trò) kiểu PRTReID")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/reid/reid_r50_v2"))
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--team-dim", type=int, default=32)
    ap.add_argument("--w-team", type=float, default=1.0)
    ap.add_argument("--w-role", type=float, default=1.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--init", type=Path, default=None, help="khởi tạo backbone + đầu ReID từ checkpoint v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-gap", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-per-seq", type=int, default=400)
    ap.add_argument("--max-seqs", type=int, default=None, help="chỉ dùng N video train (chạy thử)")
    ap.add_argument("--max-hours", type=float, default=11.0, help="dừng an toàn trước giới hạn phiên Kaggle")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda"
    va = eval_subset(load_index(a.crops, "valid"), a.eval_per_seq, a.seed)
    tr = load_index(a.crops, "train")
    if a.max_seqs:
        tr = tr[tr.seq.isin(sorted(tr.seq.unique())[: a.max_seqs])].reset_index(drop=True)
    keys = {k: i for i, k in enumerate(sorted(tr.pid_key.unique()))}
    labels = tr.pid_key.map(keys).to_numpy()
    tlab = team_labels(tr)
    rlab = tr.role.map({r: i for i, r in enumerate(ROLES)}).fillna(-1).astype(int).to_numpy()
    seq_id = {s: i for i, s in enumerate(sorted(tr.seq.unique()))}
    t2s = torch.tensor([seq_id[s] for s in tr.seq], dtype=torch.long)
    print(f"device={device} | train {len(tr)} ảnh, {len(keys)} danh tính, {tr.seq.nunique()} video, "
          f"{(tlab >= 0).mean():.0%} ảnh có đội | vai trò {pd.Series(rlab).value_counts().to_dict()} | "
          f"valid {len(va)} ảnh")
    ds = MTDataset(tr.file, labels, tlab, rlab, train=True)
    ds_idx = torch.arange(len(ds))
    sampler = VideoPKSampler(tr, labels, a.V, a.P, a.K, a.seed)

    class _WithIdx(torch.utils.data.Dataset):          # trả cả chỉ số ảnh để biết ảnh thuộc video nào
        def __len__(self):
            return len(ds)

        def __getitem__(self, i):
            return (*ds[i], int(ds_idx[i]))

    dl = torch.utils.data.DataLoader(_WithIdx(), batch_sampler=sampler, num_workers=a.workers,
                                     pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    model = MTReIDNet(len(keys), a.backbone, a.dim, pretrained=not a.no_pretrained, team_dim=a.team_dim,
                      n_roles=len(ROLES)).to(device)
    if a.init:
        ck = torch.load(a.init, map_location=device, weights_only=False)
        miss = model.load_state_dict(ck["state_dict"], strict=False)
        print(f"init từ {a.init}: thiếu {len(miss.missing_keys)} khoá (đầu đội/vai trò/classifier)")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=5e-4)
    total, warm = a.epochs * len(sampler), a.warmup * len(sampler)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    cfg = {"backbone": a.backbone, "dim": a.dim, "input_hw": list(INPUT_HW), "multitask": True,
           "team_dim": a.team_dim, "roles": list(ROLES)}
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "log.csv"
    log.write_text("epoch,loss,id,tri,team,role,mAP,mAP_same_team,team_acc,role_acc,sec\n", encoding="utf-8")
    best, t_start = -1.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, L = time.time(), []
        for x, y, tm, rl, ii in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            tm, rl = tm.to(device), rl.to(device)
            sq = t2s[ii].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
                feat, logit, temb, rlog = model(x)
                l_id = ce(logit.float(), y)
                l_tri = batch_hard_triplet(feat.float(), y)
                l_team = team_triplet(temb.float(), tm, sq)
                l_role = focal(rlog.float(), rl)
                loss = l_id + l_tri + a.w_team * l_team + a.w_role * l_role
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            L.append((loss.item(), l_id.item(), l_tri.item(), l_team.item(), l_role.item()))
        L = np.mean(L, axis=0)
        m = {"all": {"mAP": np.nan}, "same_team": {"mAP": np.nan}, "team_acc": np.nan, "role_acc": np.nan}
        last = ep == a.epochs or (time.time() - t_start) / 3600 > a.max_hours
        if ep % a.eval_every == 0 or last:
            m = evaluate_mt(model, va, device, half, a.min_gap)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{ep},{L[0]:.4f},{L[1]:.4f},{L[2]:.4f},{L[3]:.4f},{L[4]:.4f},{m['all']['mAP']:.4f},"
                    f"{m['same_team']['mAP']:.4f},{m['team_acc']:.4f},{m['role_acc']:.4f},{time.time() - t0:.0f}\n")
        print(f"ep {ep:02d} loss {L[0]:.3f} (id {L[1]:.3f} tri {L[2]:.3f} đội {L[3]:.3f} vai trò {L[4]:.3f}) | "
              f"mAP {m['all']['mAP']:.3f} cùng đội {m['same_team']['mAP']:.3f} | chia đội {m['team_acc']:.3f} | "
              f"vai trò {m['role_acc']:.3f} | {time.time() - t0:.0f}s", flush=True)
        extra = {"epoch": ep, "val": m}
        save_reid(a.out / "last.pt", model, cfg, extra)
        if np.isfinite(m["same_team"]["mAP"]) and m["same_team"]["mAP"] > best:
            best = m["same_team"]["mAP"]
            save_reid(a.out / "best.pt", model, cfg, extra)
            (a.out / "metrics.json").write_text(json.dumps({"best_epoch": ep, **m}, indent=2, default=float),
                                                encoding="utf-8")
        if last:
            break
    print(f"✅ best mAP (cùng đội) {best:.3f} -> {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
