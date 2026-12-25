"""ReID: mạng, đánh giá truy hồi, sampler theo video, nối tracklet, GNN có ReID - trên dữ liệu giả."""

import numpy as np
import pandas as pd
import pytest

from soccer_tracking.tracking.merge import merge_tracks
from soccer_tracking.types import Detection

torch = pytest.importorskip("torch")


def test_reid_model_roundtrip(tmp_path):
    pytest.importorskip("torchvision")
    from soccer_tracking.reid.model import ReIDNet, embed, load_reid, save_reid
    m = ReIDNet(n_ids=7, backbone="resnet18", dim=16, pretrained=False)
    m.train()
    feat, logit = m(torch.randn(4, 3, 256, 128))
    assert feat.shape == (4, 16) and logit.shape == (4, 7)
    m.eval()
    crops = [np.random.randint(0, 255, (h, 40, 3), np.uint8) for h in (60, 90, 120)]
    e = embed(m, crops)
    assert e.shape == (3, 16) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
    save_reid(tmp_path / "r.pt", m, {"backbone": "resnet18", "dim": 16})
    m2, _ = load_reid(tmp_path / "r.pt")
    assert np.allclose(embed(m2, crops), e, atol=1e-5)


def test_retrieval_metrics_and_sampler():
    from soccer_tracking.reid.train import VideoPKSampler, batch_hard_triplet, retrieval_metrics
    rng = np.random.default_rng(0)
    rows, E = [], []
    centers = rng.normal(size=(6, 8))
    for tid in range(6):
        for f in range(0, 300, 25):
            rows.append({"seq": "A" if tid < 3 else "B", "track_id": tid, "frame": f, "team": tid % 2,
                         "occluded": False})
            E.append(centers[tid] + 0.05 * rng.normal(size=8))
    df = pd.DataFrame(rows)
    E = np.array(E)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    m = retrieval_metrics(E, df, min_gap=50)
    assert m["mAP"] > 0.99 and m["rank1"] == 1.0
    m_rand = retrieval_metrics(rng.normal(size=E.shape), df, min_gap=50)
    assert m_rand["mAP"] < 0.8
    labels = df.track_id.to_numpy()
    s = VideoPKSampler(df, labels, V=2, P=2, K=3)
    b = next(iter(s))
    assert len(b) == 2 * 2 * 3
    assert df.seq.iloc[b].nunique() == 2 and len(set(labels[b])) == 4
    feat = torch.tensor(E[b], dtype=torch.float32)
    assert float(batch_hard_triplet(feat, torch.tensor(labels[b]))) < 0.3


def _tracks(rows):
    df = pd.DataFrame(rows, columns=["frame_id", "track_id", "x1", "y1", "x2", "y2", "X_m", "Y_m", "team_id"])
    df["conf"], df["class_id"], df["u"], df["v"], df["is_predicted"] = 1.0, 2, 0.0, 0.0, 0
    return df


def _scene(gaps):
    """2 cầu thủ; cầu thủ A bị đứt thành 2 ID (1 và 3) ở các frame trong `gaps`. Đặc trưng = vector của người."""
    rng = np.random.default_rng(1)
    emb = {"A": rng.normal(size=8), "B": rng.normal(size=8)}
    rows, dets, feat = [], {}, {}
    for f in range(100):
        lst, fe = [], []
        for who, x0 in (("A", 100), ("B", 900)):
            if who == "A" and f in gaps:
                continue
            tid = (1 if f < min(gaps) else 3) if who == "A" else 2
            box = (x0 + f, 300.0, x0 + f + 40, 400.0)
            lst.append(Detection(f, box, 1.0, 2, "player", len(lst)))
            v = emb[who] + 0.05 * rng.normal(size=8)
            fe.append(v / np.linalg.norm(v))
            rows.append((f, tid, *box, 10 + 0.04 * f + (0 if who == "A" else 40), 30.0, -1))
        dets[f], feat[f] = lst, np.array(fe)
    return _tracks(rows), dets, feat


def test_merge_reconnects_same_player():
    tr, dets, feat = _scene(range(40, 60))
    out, st = merge_tracks(tr, dets, feat, {2: "player"}, thresh=0.6)
    assert st["n_merged"] == 1 and set(out.track_id) == {1, 2}
    # ID 3 thật ra là người khác (ngoại hình khác) -> không nối
    other = np.random.default_rng(9).normal(size=8)
    feat2 = {f: (np.vstack([other / np.linalg.norm(other), v[1:]]) if f >= 60 else v) for f, v in feat.items()}
    _, st = merge_tracks(tr, dets, feat2, {2: "player"}, thresh=0.6)
    assert st["n_merged"] == 0


def test_merge_respects_physics_and_team():
    tr, dets, feat = _scene(range(40, 60))
    far = tr.copy()
    far.loc[far.track_id == 3, "X_m"] += 80            # quay lại cách 80 m sau 0.8 s -> không thể
    _, st = merge_tracks(far, dets, feat, {2: "player"}, thresh=0.6)
    assert st["n_merged"] == 0
    tm = tr.copy()
    tm.loc[tm.track_id == 1, "team_id"] = 0
    tm.loc[tm.track_id == 3, "team_id"] = 1
    _, st = merge_tracks(tm, dets, feat, {2: "player"}, thresh=0.6)
    assert st["n_merged"] == 0


def test_gnn_with_reid(tmp_path):
    pytest.importorskip("torch_geometric")
    from dataclasses import asdict

    from soccer_tracking.datasets.seq import load_seq, sim_to_seq
    from soccer_tracking.gnn.graph import GraphConfig, window_graphs
    from soccer_tracking.gnn.model import EdgeMPN, save_checkpoint
    from soccer_tracking.sim.scene import SimConfig, simulate
    from soccer_tracking.tracking.registry import load_tracker_config, resolve
    from soccer_tracking.tracking.run import load_seq_inputs, run_one

    sim = simulate(SimConfig(n_frames=60, seed=5))
    d = sim_to_seq(sim, tmp_path / "seq", "s")
    gid = np.load(d / "det_gt_id.npy")
    rng = np.random.default_rng(0)
    C = rng.normal(size=(gid.max() + 2, 16))
    R = C[gid + 1] + 0.1 * rng.normal(size=(len(gid), 16))
    np.save(d / "reid.npy", (R / np.linalg.norm(R, axis=1, keepdims=True)).astype(np.float16))
    seq = load_seq(d)
    assert seq.reid_by_frame is not None
    gcfg = GraphConfig(window=6, use_reid=True, reid_dim=16)
    gs = window_graphs(seq, gcfg, stride=10)
    assert gs[0].x.shape[1] == gcfg.node_dim() and gs[0].edge_attr.shape[1] == gcfg.edge_dim()
    y, rd = torch.cat([g.y for g in gs]), torch.cat([g.edge_attr[:, -1] for g in gs])
    assert rd[y > 0.5].mean() < rd[y < 0.5].mean()       # cạnh đúng có khoảng cách ReID nhỏ hơn
    model = EdgeMPN(gcfg.node_dim(), gcfg.edge_dim(), hn=16, he=16, steps=2)
    ck = tmp_path / "m.pt"
    save_checkpoint(ck, model, asdict(gcfg), dict(node_in=gcfg.node_dim(), edge_in=gcfg.edge_dim(), hn=16, he=16,
                                                  steps=2))
    cfg = load_tracker_config("configs/tracker.yaml")
    spec = {**resolve(cfg, "gnn"), "checkpoint": str(ck)}
    inp = load_seq_inputs(d, "dynamic")
    inp["gt"] = None
    assert inp["reid"] is not None
    df, _ = run_one(inp, "gnn_reid", spec, cfg.get("common", {}), "class")
    assert len(df) > 0


def test_crops_and_extract(tmp_path):
    pytest.importorskip("torchvision")
    from soccer_tracking.gsr.prepare import prepare_sequence
    from soccer_tracking.gsr.synthetic import make_fake_dataset
    from soccer_tracking.reid.crops import export_sequence
    from soccer_tracking.reid.extract import extract_sequence
    from soccer_tracking.reid.model import ReIDNet

    data = make_fake_dataset(tmp_path / "SoccerNetGS", "valid", n=1, n_frames=20, images=True)
    seq = data / "valid" / "SNGS-900"
    rows = export_sequence(seq, tmp_path / "crops" / "SNGS-900", stride=5, min_h=10)
    assert rows and (tmp_path / "crops" / rows[0]["path"]).exists()
    out = tmp_path / "out" / "SNGS-900"
    prepare_sequence(seq, out, "valid", "gt", "gt")
    m = ReIDNet(0, "resnet18", 16, pretrained=False).eval()
    r = extract_sequence(out, data, m, "cpu", False, batch=64, hist=True)
    E = np.load(out / "reid.npy")
    assert E.shape == (r["n_dets"], 16) and (out / "appearance.npy").exists()
