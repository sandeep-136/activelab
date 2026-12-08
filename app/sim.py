"""Synthetic labelling problems. Two informative features plus three noise features."""
import numpy as np

from . import active

DATASETS = {
    "separable": {"label": "Easy, well separated", "about": "Two clear groups. Few labels should already be enough."},
    "overlap": {"label": "Classes overlap", "about": "The two groups overlap a lot, so some points can never be classified surely."},
    "imbalanced": {"label": "Rare positives (5%)", "about": "Only about 5% of the pool is positive. Scored with balanced accuracy, the average of the two class recalls."},
    "noisy": {"label": "15% wrong labels", "about": "The groups are clear, but 15% of the labels you can buy are wrong, so no model can score perfectly."},
}
POOL, TEST = 1500, 1500


def make(name, n, rng):
    sep, p_pos, flip = {"separable": (2.4, 0.5, 0.0), "overlap": (1.0, 0.5, 0.0),
                        "imbalanced": (2.0, 0.05, 0.0), "noisy": (2.2, 0.5, 0.15)}[name]
    y = (rng.random(n) < p_pos).astype(float)
    X = rng.normal(size=(n, 5))
    X[:, 0] += (y * 2 - 1) * sep / 2
    X[:, 1] += (y * 2 - 1) * sep / 4
    return X, y


def split(name, seed):
    rng = np.random.default_rng(seed)
    Xp, yp = make(name, POOL, rng)
    Xt, yt = make(name, TEST, rng)
    flip = {"noisy": 0.15}.get(name, 0.0)
    yobs = yp.copy()
    if flip:
        f = rng.random(POOL) < flip
        yobs[f] = 1 - yobs[f]
    mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
    return (Xp - mu) / sd, yobs, (Xt - mu) / sd, yt


def curves(name, reps, seed, budget=100):
    out = {k: [] for k in active.STRATEGIES}
    counts = None
    for r in range(reps):
        Xp, yp, Xt, yt = split(name, seed * 1000 + r)
        for k in active.STRATEGIES:
            counts, accs, _ = active.run(k, Xp, yp, Xt, yt, budget=budget, seed=seed * 1000 + r)
            out[k].append(accs)
    mean = {k: np.mean(v, 0).tolist() for k, v in out.items()}
    sd = {k: np.std(v, 0).tolist() for k, v in out.items()}
    return {"counts": counts, "mean": mean, "sd": sd, "reps": reps, "raw": out}


def run(name, reps, seed):
    c = curves(name, reps, seed)
    c.pop("raw")
    c.update({"dataset": name, "seed": seed})
    return c
