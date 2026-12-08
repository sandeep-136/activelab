"""Pool-based active learning with a logistic regression, NumPy only."""
import numpy as np

STRATEGIES = {
    "random": "Random",
    "uncertainty": "Uncertainty (closest to 50%)",
    "committee": "Committee disagreement (5 bootstrap models)",
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, l2=1.0, iters=30):
    """Ridge-penalised logistic regression by Newton steps (IRLS). The bias is not penalised."""
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(A.shape[1])
    pen = np.full(A.shape[1], l2); pen[-1] = 0.0
    for _ in range(iters):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p) + 1e-6)[:, None]).T @ A + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def proba(w, X):
    return sigmoid(np.hstack([X, np.ones((len(X), 1))]) @ w)


def balanced_accuracy(p, y):
    pred = p >= 0.5
    pos, neg = y == 1, y == 0
    tpr = np.mean(pred[pos]) if pos.any() else 0.0
    tnr = np.mean(~pred[neg]) if neg.any() else 0.0
    return float((tpr + tnr) / 2)


def _bootstrap_fit(X, y, rng):
    for _ in range(20):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            return fit(X[idx], y[idx])
    return fit(X, y)


def scores(strategy, Xl, yl, Xp, rng):
    """Higher score = ask for this label sooner."""
    if strategy == "random":
        return rng.random(len(Xp))
    if strategy == "uncertainty":
        return -np.abs(proba(fit(Xl, yl), Xp) - 0.5)
    ps = np.array([proba(_bootstrap_fit(Xl, yl, rng), Xp) for _ in range(5)])
    return ps.var(axis=0)


def run(strategy, Xpool, ypool, Xtest, ytest, budget=100, start=10, batch=5, seed=0):
    """Returns (label counts, balanced accuracy at each count, order the labels were bought in)."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(ypool == 1); neg = np.flatnonzero(ypool == 0)
    k = start // 2
    labeled = list(rng.choice(pos, min(k, len(pos)), replace=False)) + list(rng.choice(neg, min(k, len(neg)), replace=False))
    mask = np.zeros(len(ypool), bool); mask[labeled] = True
    counts, accs = [], []
    while True:
        w = fit(Xpool[mask], ypool[mask])
        counts.append(int(mask.sum())); accs.append(balanced_accuracy(proba(w, Xtest), ytest))
        if mask.sum() >= budget:
            break
        free = np.flatnonzero(~mask)
        s = scores(strategy, Xpool[mask], ypool[mask], Xpool[free], rng)
        take = free[np.argsort(-s, kind="stable")[: min(batch, budget - int(mask.sum()))]]
        mask[take] = True
        labeled.extend(int(t) for t in take)
    return counts, accs, [int(i) for i in labeled]
