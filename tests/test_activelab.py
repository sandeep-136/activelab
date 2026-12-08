import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import active, parse, sim
from app.main import app

client = TestClient(app)


def test_fit_separates_a_clear_direction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)); y = (X[:, 0] > 0).astype(float)
    w = active.fit(X, y)
    assert abs(w[0]) > 5 * abs(w[1]) and w[0] > 0
    assert np.mean((active.proba(w, X) >= .5) == y) > 0.95


def test_fit_matches_gradient_check_at_optimum():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)); y = (rng.random(200) < active.sigmoid(X[:, 0])).astype(float)
    w = active.fit(X, y, l2=1.0)
    A = np.hstack([X, np.ones((200, 1))])
    pen = np.array([1, 1, 1, 0.0])
    g = A.T @ (active.sigmoid(A @ w) - y) + pen * w
    assert np.abs(g).max() < 1e-6


def test_balanced_accuracy_values():
    assert active.balanced_accuracy(np.array([.9, .9, .1, .1]), np.array([1, 1, 0, 0])) == 1.0
    assert active.balanced_accuracy(np.array([.9, .9, .9, .9]), np.array([1, 0, 0, 0])) == 0.5


@pytest.mark.parametrize("strategy", list(active.STRATEGIES))
def test_run_budget_no_repeats_and_start_has_both_classes(strategy):
    Xp, yp, Xt, yt = sim.split("overlap", 3)
    counts, accs, order = active.run(strategy, Xp, yp, Xt, yt, budget=60, seed=4)
    assert counts[0] == 10 and counts[-1] == 60 and counts == sorted(counts)
    assert len(order) == 60 and len(set(order)) == 60
    assert set(yp[order[:10]]) == {0.0, 1.0}
    assert len(accs) == len(counts)


def test_run_is_deterministic_per_seed_and_differs_across_seeds():
    Xp, yp, Xt, yt = sim.split("separable", 1)
    a = active.run("committee", Xp, yp, Xt, yt, budget=40, seed=2)
    assert a == active.run("committee", Xp, yp, Xt, yt, budget=40, seed=2)
    assert a[2] != active.run("committee", Xp, yp, Xt, yt, budget=40, seed=3)[2]


def test_uncertainty_picks_points_nearer_to_the_boundary_than_random():
    Xp, yp, Xt, yt = sim.split("separable", 5)
    _, _, ou = active.run("uncertainty", Xp, yp, Xt, yt, budget=40, seed=1)
    _, _, orr = active.run("random", Xp, yp, Xt, yt, budget=40, seed=1)
    assert np.abs(Xp[ou[10:], 0]).mean() < np.abs(Xp[orr[10:], 0]).mean()


def test_more_labels_help_on_an_easy_problem():
    c = sim.curves("separable", 6, 5)
    for k, v in c["mean"].items():
        assert v[-1] > v[0]


def test_noisy_dataset_flips_about_15_percent_of_pool_labels():
    rng = np.random.default_rng(0)
    flips = []
    for s in range(5):
        _, yobs, _, _ = sim.split("noisy", s)
        r = np.random.default_rng(s); Xp, ytrue = sim.make("noisy", sim.POOL, r)
        flips.append(np.mean(yobs != ytrue))
    assert 0.12 < np.mean(flips) < 0.18


def test_parse_rules():
    rows = "a,b,label\n" + "\n".join(f"{i},{i%5},{i%2}" for i in range(200))
    names, X, y, _ = parse.parse_csv(rows)
    assert names == ["a", "b"] and X.shape == (200, 2)
    with pytest.raises(ValueError, match="at least"):
        parse.parse_csv("a,label\n1,0\n2,1")


def test_api_run_validation_and_upload():
    assert client.get("/api/run?dataset=nope").status_code == 400
    r = client.get("/api/run?dataset=overlap&seed=2")
    assert r.status_code == 200 and set(r.json()["mean"]) == set(active.STRATEGIES) and "raw" not in r.json()
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3)); y = (X[:, 0] + rng.normal(0, .8, 300) > 0).astype(int)
    text = "x1,x2,x3,label\n" + "\n".join(f"{a:.4f},{b:.4f},{c:.4f},{l}" for (a, b, c), l in zip(X, y))
    u = client.post("/api/upload", json={"text": text})
    assert u.status_code == 200 and u.json()["counts"][-1] == 70  # 210-row pool, budget is a third of it
    assert client.post("/api/upload", json={"text": "hello"}).status_code == 400


def test_health_and_benchmark():
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/api/benchmark").json()["repeats"] == 100
