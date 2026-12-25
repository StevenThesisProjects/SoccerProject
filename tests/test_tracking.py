import numpy as np
import pytest

from soccer_tracking.io import tracks_to_df
from soccer_tracking.sim.scene import SimConfig, simulate
from soccer_tracking.tracking.assoc import angle_cost, iou_matrix, linear_assignment
from soccer_tracking.tracking.base import run_tracker
from soccer_tracking.tracking.kalman import measurement_cov, pitch_kf, sort_kf, sort_predict, x_to_xyxy, xyxy_to_z
from soccer_tracking.tracking.pitch_tracker import PitchTracker, cosine_distance
from soccer_tracking.tracking.sort import SortTracker
from soccer_tracking.types import Detection


@pytest.fixture(scope="module")
def sim():
    return simulate(SimConfig(n_frames=150, seed=3))


def id_purity(tracks, sim) -> float:
    """Tỉ lệ track mà >= 90% detection thuộc cùng 1 GT id (đo nhanh, không cần TrackEval)."""
    gt_of = {}
    for f, dets in sim.dets_by_frame.items():
        for d, g in zip(dets, sim.det_gt_id[f], strict=True):
            gt_of[(f, tuple(np.round(d.bbox, 3)))] = g
    by_track = {}
    for t in tracks:
        g = gt_of.get((t.frame_id, tuple(np.round(t.bbox, 3))))
        if g is not None:
            by_track.setdefault(t.track_id, []).append(g)
    pur = [np.max(np.unique(v, return_counts=True)[1]) / len(v) >= 0.9 for v in by_track.values() if len(v) >= 10]
    return float(np.mean(pur))


def test_kalman_and_assoc():
    b = (100, 200, 140, 300)
    assert np.allclose(x_to_xyxy(xyxy_to_z(b)), b)
    kf = sort_kf(b)
    for k in range(1, 6):
        sort_predict(kf)
        kf.update(xyxy_to_z((100 + 5 * k, 200, 140 + 5 * k, 300)))
    assert kf.x[4] == pytest.approx(5, abs=1.5)            # học được vận tốc u
    pk = pitch_kf((10, 20), dt=0.04)
    for k in range(1, 26):
        pk.predict()
        pk.update(np.array([10 + 0.2 * k, 20]))            # 5 m/s theo X
    assert pk.x[2] == pytest.approx(5, abs=0.5)
    H = np.array([[0.05, 0.01, -10], [0.002, 0.12, -30], [1e-5, 8e-4, 1]])
    R_near, R_far = measurement_cov((900, 1000), H), measurement_cov((900, 300), H)
    assert np.trace(R_far) > np.trace(R_near)              # xa camera -> nhiễu đo lớn hơn
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    assert iou[0, 0] == 1 and iou[0, 1] == pytest.approx(25 / 175) and iou[0, 2] == 0
    m, ut, ud = linear_assignment(np.array([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]]), 0.4)
    assert m.tolist() == [[0, 0], [1, 1]] and ut.tolist() == [2] and ud.tolist() == []
    ang = angle_cost(np.array([[1.0, 0]]), np.zeros((1, 2)), np.array([[1.0, 0], [-1.0, 0]]), np.array([True]))
    assert ang[0, 0] == pytest.approx(0) and ang[0, 1] == pytest.approx(1)


def test_sort_and_pitch_trackers(sim):
    n = sim.cfg.n_frames
    sort_tr = run_tracker(SortTracker(25), sim.dets_by_frame, sim.H_per_frame, n_frames=n)
    pitch_tr = run_tracker(PitchTracker(25), sim.dets_by_frame, sim.H_per_frame, n_frames=n)
    df = tracks_to_df(pitch_tr)
    assert {"X_m", "Y_m", "u", "v"} <= set(df.columns) and df["X_m"].notna().all()
    assert id_purity(pitch_tr, sim) >= 0.9
    assert id_purity(pitch_tr, sim) >= id_purity(sort_tr, sim) - 0.05
    # pitch tracker không có H -> vẫn chạy (lùi về IoU)
    no_h = run_tracker(PitchTracker(25), sim.dets_by_frame, None, n_frames=n)
    assert len(no_h) > 0 and tracks_to_df(no_h)["X_m"].isna().all()


def test_team_cost_blocks_cross_team_swap():
    """2 cầu thủ khác đội đổi chỗ sát nhau: có team cost thì không đổi ID."""
    H = np.diag([0.1, 0.1, 1.0])          # 1 px = 0.1 m
    trk = PitchTracker(25, use_iou=False, d_norm=3.0, min_hits=1)

    def det(f, x):
        return Detection(f, (x - 5, 100, x + 5, 200), 0.9, 2, "player")
    ids = []
    for f in range(30):
        xa, xb = 400 + 2 * f, 460 - 2 * f       # chạy ngược chiều, gặp nhau ở frame ~15
        out = trk.update(f, [det(f, xa), det(f, xb)], H, teams=[0, 1])
        ids.append({round(t.bbox[0] + 5): (t.track_id, t.team_id) for t in out})
    first = ids[0]
    last = ids[-1]
    team_of_id = {tid: tm for tid, tm in first.values()}
    assert all(team_of_id[tid] == tm for tid, tm in last.values())


def test_ocr_reconnects_after_occlusion():
    H = np.diag([0.1, 0.1, 1.0])
    trk = PitchTracker(25, min_hits=1, max_age=40, use_ocr=True)
    seen = []
    for f in range(60):
        dets = [] if 20 <= f < 40 else [Detection(f, (500 + f - 5, 100, 500 + f + 5, 200), 0.9, 2, "player")]
        seen += [t.track_id for t in trk.update(f, dets, H)]
    assert len(set(seen)) == 1


def test_gnn_graph_and_tracker(sim, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from soccer_tracking.datasets.seq import load_seq, sim_to_seq
    from soccer_tracking.gnn.graph import GraphConfig, window_graphs
    from soccer_tracking.gnn.model import EdgeMPN, edge_loss, save_checkpoint
    from soccer_tracking.gnn.tracker import GNNTracker
    from soccer_tracking.tracking.oc import ocr_associate  # noqa: F401  (GNN dùng lại OCR)

    seq = load_seq(sim_to_seq(sim, tmp_path / "seq", "s"))
    gcfg = GraphConfig(window=6)
    gs = window_graphs(seq, gcfg, stride=10)
    assert gs and gs[0].x.shape[1] == gcfg.node_dim() and gs[0].edge_attr.shape[1] == gcfg.edge_dim()
    assert 0.2 < float(torch.cat([g.y for g in gs]).mean()) < 0.95
    model = EdgeMPN(gcfg.node_dim(), gcfg.edge_dim(), hn=16, he=16, steps=2)
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(30):
        for g in gs[:4]:
            loss = edge_loss(model(g.x, g.edge_index, g.edge_attr), g.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ck = tmp_path / "m.pt"
    from dataclasses import asdict
    save_checkpoint(ck, model, asdict(gcfg), dict(node_in=gcfg.node_dim(), edge_in=gcfg.edge_dim(), hn=16, he=16,
                                                  steps=2))
    trk = GNNTracker(25, checkpoint=str(ck))
    out = run_tracker(trk, seq.dets_by_frame, seq.H, appearance_by_frame=seq.app_by_frame, n_frames=60)
    assert len(out) > 0 and len({t.track_id for t in out}) < 60


def test_reid_cost_separates_close_players():
    """Hai người đứng sát nhau rồi đổi chỗ nhanh: chỉ vị trí thì nhầm ID, thêm cost ReID thì giữ đúng (B_tuned_reid)."""
    H = np.diag([0.05, 0.05, 1.0])                                   # 20 px = 1 m
    hist = np.full(48, 1 / 48)
    fa, fb = np.r_[hist, 1.0, 0.0], np.r_[hist, 0.0, 1.0]

    def det(f, x, i):
        return Detection(f, (x - 10, 340.0, x + 10, 400.0), 0.9, 0, "player", i)

    def run(**kw):
        tr = PitchTracker(use_team=False, use_ocm=False, use_ocr=False, use_oru=False, min_hits=1, **kw)
        ids = []
        for f in range(12):
            xa, xb = (400.0, 408.0) if f < 8 else (408.0, 400.0)     # frame 8: đổi chỗ
            out = tr.update(f, [det(f, xa, 0), det(f, xb, 1)], H, None, np.array([fa, fb]))
            ids.append({round(sum(t.bbox[::2]) / 2): t.track_id for t in out})
        return ids[7], ids[11]

    before, after = run()
    assert before[400] == after[400]                                 # chỉ vị trí: ID dính vào chỗ đứng -> nhầm người
    before, after = run(use_reid=True, w_reid=0.5)
    assert before[400] == after[408] and before[408] == after[400]


def test_cosine_distance_missing_feature_costs_nothing():
    C = cosine_distance(np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(C, [[0.0, 1.0], [0.0, 0.0]])
