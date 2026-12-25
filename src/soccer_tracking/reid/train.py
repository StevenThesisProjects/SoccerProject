"""Train ReID trên ảnh cắt SoccerNet-GSR (reid/crops.py). Chạy trên GPU của PC hoặc Kaggle; CPU chỉ để thử.

    python -m soccer_tracking.reid.train --crops outputs/reid/crops --out outputs/reid/reid_r50_v1
    python -m soccer_tracking.reid.train --crops outputs/reid/crops --eval-only --model outputs/reid/reid_r50_v1/best.pt

Batch "theo video": mỗi batch lấy V video × P danh tính × K ảnh. Âm tính khó nhất là đồng đội cùng màu áo trong CÙNG
video, nên gom danh tính theo video làm triplet loss học đúng việc phân biệt họ (thay vì phân biệt hai đội khác màu).
Loss: cross-entropy (label smoothing 0.1) trên mọi danh tính train + batch-hard triplet (margin 0.3).

Đánh giá (valid, giống tình huống cầu thủ quay lại khung hình): mỗi video, query = ảnh không bị che, gallery = ảnh cùng
video cách query ≥ `min_gap` frame; báo mAP / rank-1, và bản "khó" chỉ giữ gallery cùng đội với query. So với
baseline histogram màu áo (đặc trưng GNN đang dùng) trên cùng giao thức.
Đầu ra: <out>/best.pt, last.pt, log.csv, metrics.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import INPUT_HW, MEAN, STD, ReIDNet, embed, load_reid, save_reid


# ───────────────────────── dữ liệu ─────────────────────────
def load_index(crops: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(crops / split / "index.csv")
    df["file"] = [str(crops / split / p) for p in df.path]
    df["pid_key"] = df.seq + "_" + df.track_id.astype(str)
    return df


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, files, labels, train: bool):
        self.files, self.labels, self.train = list(files), np.asarray(labels), train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = cv2.imread(self.files[i])
        h, w = INPUT_HW
        if img is None:
            img = np.zeros((h, w, 3), np.uint8)
        img = cv2.resize(img, (w, h))
        if self.train:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            p = 10                                    # pad + random crop
            img = cv2.copyMakeBorder(np.ascontiguousarray(img), p, p, p, p, cv2.BORDER_CONSTANT)
            y, x = np.random.randint(0, 2 * p + 1, 2)
            img = img[y:y + h, x:x + w]
        x = ((img[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x))
        if self.train and np.random.rand() < 0.5:    # random erasing (che một mảng, giả lập bị người khác che)
            a = np.random.uniform(0.02, 0.3) * h * w
            r = np.exp(np.random.uniform(np.log(0.3), np.log(3.3)))
            eh, ew = int(min(h, np.sqrt(a * r))), int(min(w, np.sqrt(a / r)))
            y0, x0 = np.random.randint(0, h - eh + 1), np.random.randint(0, w - ew + 1)
            x[:, y0:y0 + eh, x0:x0 + ew] = torch.randn(3, eh, ew)
        return x, int(self.labels[i])


class VideoPKSampler(torch.utils.data.Sampler):
    """Mỗi batch: V video × P danh tính × K ảnh (lấy lặp nếu danh tính có < K ảnh)."""

    def __init__(self, df: pd.DataFrame, labels, V=4, P=8, K=4, seed=0):
        self.V, self.P, self.K = V, P, K
        self.rng = np.random.default_rng(seed)
        lab = np.asarray(labels)
        self.by_pid = {p: np.where(lab == p)[0] for p in np.unique(lab)}
        pid_seq = pd.Series(df.seq.to_numpy(), index=lab).groupby(level=0).first()
        self.by_seq = {s: g.index.to_numpy() for s, g in pid_seq.groupby(pid_seq)}
        self.by_seq = {s: p for s, p in self.by_seq.items() if len(p) >= 2}
        self.n_batches = max(1, len(lab) // (V * P * K))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        seqs = list(self.by_seq)
        for _ in range(self.n_batches):
            batch = []
            for s in self.rng.choice(seqs, min(self.V, len(seqs)), replace=False):
                pids = self.by_seq[s]
                for p in self.rng.choice(pids, min(self.P, len(pids)), replace=False):
                    idx = self.by_pid[p]
                    batch += list(self.rng.choice(idx, self.K, replace=len(idx) < self.K))
            yield batch


def batch_hard_triplet(feat, labels, margin=0.3):
    d = torch.cdist(feat, feat)
    same = labels[:, None] == labels[None, :]
    pos = (d * same.float()).max(1).values
    neg = (d + same.float() * 1e6).min(1).values
    return nn.functional.relu(pos - neg + margin).mean()


# ───────────────────────── đánh giá ─────────────────────────
def retrieval_metrics(E: np.ndarray, df: pd.DataFrame, min_gap: int = 50, same_team: bool = False,
                      max_query: int = 200, seed: int = 0, sim_fn=None) -> dict:
    """mAP / rank-1 trong từng video. E: (N, D) đã chuẩn hoá (cosine) hoặc dùng `sim_fn(Q, G)`."""
    rng = np.random.default_rng(seed)
    aps, r1 = [], []
    sim_fn = sim_fn or (lambda q, g: q @ g.T)
    df = df.reset_index(drop=True)
    fr, tid, team = df.frame.to_numpy(), df.track_id.to_numpy(), df.team.astype(str).to_numpy()
    for _, g in df.groupby("seq"):
        idx = g.index.to_numpy()
        q_idx = idx[~g.occluded.to_numpy(bool)]
        if len(q_idx) > max_query:
            q_idx = rng.choice(q_idx, max_query, replace=False)
        S = sim_fn(E[q_idx], E[idx])
        for qi, q in enumerate(q_idx):
            ok = np.abs(fr[idx] - fr[q]) >= min_gap
            if same_team:
                ok &= (team[idx] == team[q]) | (tid[idx] == tid[q])
            pos = (tid[idx] == tid[q]) & ok
            if not pos.any() or ok.sum() < 2:
                continue
            s, y = S[qi][ok], pos[ok]
            order = np.argsort(-s)
            y = y[order]
            hits = np.cumsum(y)
            aps.append(float((hits[y] / (np.where(y)[0] + 1)).mean()))
            r1.append(float(y[0]))
    return {"mAP": float(np.mean(aps)) if aps else float("nan"), "rank1": float(np.mean(r1)) if r1 else float("nan"),
            "n_query": len(aps)}


def hist_features(files) -> np.ndarray:
    """Baseline: histogram màu áo 48 chiều (appearance.torso_hist) trên ảnh cắt."""
    from ..appearance import torso_hist
    out = []
    for f in files:
        img = cv2.imread(f)
        out.append(torso_hist(img, (0, 0, img.shape[1], img.shape[0])))
    return np.array(out, np.float32)


def evaluate(model, df: pd.DataFrame, device, half: bool, min_gap: int) -> dict:
    E = embed(model, [cv2.imread(f) for f in df.file], device, half=half)
    return {"all": retrieval_metrics(E, df, min_gap), "same_team": retrieval_metrics(E, df, min_gap, True)}


def eval_subset(df: pd.DataFrame, max_per_seq: int = 400, seed: int = 0) -> pd.DataFrame:
    parts = [g.sample(min(len(g), max_per_seq), random_state=seed) for _, g in df.groupby("seq")]
    return pd.concat(parts).sort_values(["seq", "frame"]).reset_index(drop=True)


# ───────────────────────── main ─────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="Train ReID cầu thủ trên SoccerNet-GSR")
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/reid/reid_r50_v1"))
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--no-pretrained", action="store_true", help="không tải trọng số ImageNet (chỉ để chạy thử)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--V", type=int, default=4, help="số video mỗi batch")
    ap.add_argument("--P", type=int, default=8, help="số danh tính mỗi video")
    ap.add_argument("--K", type=int, default=4, help="số ảnh mỗi danh tính")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-gap", type=int, default=50, help="đánh giá: gallery cách query ≥ N frame (2 s)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-per-seq", type=int, default=400, help="số ảnh valid mỗi video dùng để đánh giá")
    ap.add_argument("--max-seqs", type=int, default=None, help="chỉ dùng N video train (chạy thử)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--model", type=Path, default=None, help="--eval-only: checkpoint cần đánh giá")
    ap.add_argument("--no-hist-baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda"
    va = eval_subset(load_index(a.crops, "valid"), a.eval_per_seq, a.seed)
    print(f"device={device} | valid đánh giá: {len(va)} ảnh, {va.pid_key.nunique()} danh tính, "
          f"{va.seq.nunique()} video")
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_hist_baseline:
        H = hist_features(va.file)
        hs = lambda q, g: np.minimum(q[:, None, :], g[None, :, :]).sum(-1)  # noqa: E731
        base = {"all": retrieval_metrics(H, va, a.min_gap, sim_fn=hs),
                "same_team": retrieval_metrics(H, va, a.min_gap, True, sim_fn=hs)}
        print(f"baseline histogram màu: {json.dumps(base)}")
        (a.out / "baseline_hist.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    if a.eval_only:
        model, _ = load_reid(a.model, device)
        m = evaluate(model, va, device, half, a.min_gap)
        print(json.dumps(m, indent=2))
        return

    tr = load_index(a.crops, "train")
    if a.max_seqs:
        tr = tr[tr.seq.isin(sorted(tr.seq.unique())[: a.max_seqs])].reset_index(drop=True)
    keys = {k: i for i, k in enumerate(sorted(tr.pid_key.unique()))}
    labels = tr.pid_key.map(keys).to_numpy()
    print(f"train: {len(tr)} ảnh, {len(keys)} danh tính, {tr.seq.nunique()} video")
    ds = CropDataset(tr.file, labels, train=True)
    sampler = VideoPKSampler(tr, labels, a.V, a.P, a.K, a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=device == "cuda",
                                     persistent_workers=a.workers > 0)
    model = ReIDNet(len(keys), a.backbone, a.dim, pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=5e-4)
    total = a.epochs * len(sampler)
    warm = a.warmup * len(sampler)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    cfg = {"backbone": a.backbone, "dim": a.dim, "input_hw": list(INPUT_HW)}
    log = a.out / "log.csv"
    log.write_text("epoch,loss,id_loss,tri_loss,mAP,rank1,mAP_same_team,rank1_same_team,sec\n", encoding="utf-8")
    best = -1.0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, L = time.time(), []
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
                feat, logit = model(x)
                l_id = ce(logit.float(), y)
                l_tri = batch_hard_triplet(feat.float(), y)
                loss = l_id + l_tri
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            L.append((loss.item(), l_id.item(), l_tri.item()))
        L = np.mean(L, axis=0)
        m = {"all": {"mAP": np.nan, "rank1": np.nan}, "same_team": {"mAP": np.nan, "rank1": np.nan}}
        if ep % a.eval_every == 0 or ep == a.epochs:
            model.eval()
            m = evaluate(model, va, device, half, a.min_gap)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{ep},{L[0]:.4f},{L[1]:.4f},{L[2]:.4f},{m['all']['mAP']:.4f},{m['all']['rank1']:.4f},"
                    f"{m['same_team']['mAP']:.4f},{m['same_team']['rank1']:.4f},{time.time() - t0:.0f}\n")
        print(f"ep {ep:02d} loss {L[0]:.3f} (id {L[1]:.3f} tri {L[2]:.3f}) | valid mAP {m['all']['mAP']:.3f} "
              f"R1 {m['all']['rank1']:.3f} | cùng đội mAP {m['same_team']['mAP']:.3f} | {time.time() - t0:.0f}s",
              flush=True)
        extra = {"epoch": ep, "val": m}
        save_reid(a.out / "last.pt", model, cfg, extra)
        if np.isfinite(m["same_team"]["mAP"]) and m["same_team"]["mAP"] > best:
            best = m["same_team"]["mAP"]
            save_reid(a.out / "best.pt", model, cfg, extra)
            (a.out / "metrics.json").write_text(json.dumps({"best_epoch": ep, **m}, indent=2), encoding="utf-8")
    print(f"✅ best mAP (cùng đội) {best:.3f} -> {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
