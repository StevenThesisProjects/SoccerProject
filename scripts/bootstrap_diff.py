"""So hai tracker trên cùng các video: chênh lệch trung bình từng video + khoảng tin cậy 95% (bootstrap theo cặp).

    python scripts/bootstrap_diff.py outputs/.../results/per_seq_test.csv gnn_reid B_tuned_reid

Lấy mẫu lại theo VIDEO (không theo frame) vì các frame trong một video phụ thuộc nhau. Khoảng tin cậy chứa 0
= chưa đủ bằng chứng hai tracker khác nhau. Video cùng một trận cũng phụ thuộc nhau, nên khoảng này còn hơi hẹp.
"""

import argparse

import numpy as np
import pandas as pd


def paired_bootstrap(diff: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """-> (trung bình, cận dưới 2.5%, cận trên 97.5%) của trung bình chênh lệch."""
    diff = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(diff), (n, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--variant", default="pitch_loc")
    ap.add_argument("--metrics", nargs="+", default=["HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag"])
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    d = d[(d.variant == a.variant) & (d.seq != "COMBINED")]
    x, y = (d[d.tracker == t].set_index("seq") for t in (a.a, a.b))
    if set(x.index) != set(y.index) or x.empty:
        raise SystemExit(f"hai tracker không cùng tập video: {len(x)} và {len(y)}")
    print(f"{a.a} - {a.b}, {len(x)} video\n| Chỉ số | Chênh lệch | KTC 95% | Số video cao hơn |\n|---|---|---|---|")
    for m in a.metrics:
        diff = (x[m] - y[m]).to_numpy()
        mean, lo, hi = paired_bootstrap(diff)
        print(f"| {m} | {mean:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {(diff > 0).sum()}/{len(diff)} |")


if __name__ == "__main__":
    main()
