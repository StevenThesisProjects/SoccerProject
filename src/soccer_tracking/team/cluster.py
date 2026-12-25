"""K-means và GMM (đường chéo) bằng numpy - không phụ thuộc scikit-learn, kết quả lặp lại được (seed cố định)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sqdist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)


def _kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = _sqdist(X, np.asarray(C)).min(1)
        s = d.sum()
        C.append(X[rng.choice(len(X), p=d / s)] if s > 0 else X[rng.integers(len(X))])
    return np.asarray(C, float)


def kmeans(X: np.ndarray, k: int = 2, n_init: int = 10, max_iter: int = 100, seed: int = 0,
           weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """-> (centers (k, d), labels (n,), inertia). `weights` tuỳ chọn cho từng mẫu."""
    X = np.asarray(X, float)
    n = len(X)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    if n < k:
        raise ValueError(f"cần ít nhất {k} mẫu, chỉ có {n}")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        lab = None
        for _ in range(max_iter):
            new = _sqdist(X, C).argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    C[j] = np.average(X[m], axis=0, weights=w[m])
                else:                                    # cụm rỗng: đặt lại vào điểm xa nhất
                    C[j] = X[_sqdist(X, C).min(1).argmax()]
        inertia = float((w * _sqdist(X, C)[np.arange(n), lab]).sum())
        if best is None or inertia < best[2]:
            best = (C.copy(), lab.copy(), inertia)
    return best


@dataclass
class GMM:
    weights: np.ndarray       # (k,)
    means: np.ndarray         # (k, d)
    vars: np.ndarray          # (k, d) phương sai đường chéo

    def _logp(self, X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        lp = []
        for j in range(len(self.weights)):
            v = self.vars[j]
            lp.append(np.log(self.weights[j] + 1e-12) - 0.5 * (d * np.log(2 * np.pi) + np.log(v).sum()
                                                            + (((X - self.means[j]) ** 2) / v).sum(1)))
        return np.stack(lp, 1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        lp = self._logp(np.asarray(X, float))
        lp -= lp.max(1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


def gmm(X: np.ndarray, k: int = 2, max_iter: int = 200, tol: float = 1e-5, reg: float = 1e-3, seed: int = 0) -> GMM:
    """EM cho GMM đường chéo, khởi tạo từ K-means."""
    X = np.asarray(X, float)
    n, d = X.shape
    C, lab, _ = kmeans(X, k, seed=seed)
    w = np.array([(lab == j).mean() for j in range(k)])
    v = np.array([X[lab == j].var(0) if (lab == j).sum() > 1 else X.var(0) for j in range(k)]) + reg
    g = GMM(np.maximum(w, 1e-3), C.copy(), v)
    prev = -np.inf
    for _ in range(max_iter):
        lp = g._logp(X)
        m = lp.max(1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(lp - m).sum(1))).sum())
        r = np.exp(lp - m)
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        g.weights = nk / n
        g.means = (r.T @ X) / nk[:, None]
        g.vars = np.stack([(r[:, j:j + 1] * (X - g.means[j]) ** 2).sum(0) / nk[j] for j in range(k)]) + reg
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    return g


def pca_fit(X: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (mean (d,), components (n_components, d))."""
    mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[:n_components]


def pca_apply(X: np.ndarray, mu: np.ndarray, comps: np.ndarray) -> np.ndarray:
    return (X - mu) @ comps.T
