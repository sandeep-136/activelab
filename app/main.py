import json
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import active, evaluate, parse, sim

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]
app = FastAPI(title="LabelBudget", docs_url=None, redoc_url=None)


class Upload(BaseModel):
    text: str
    seed: int = 1


@lru_cache(maxsize=1)
def _bench():
    path = os.path.join(BASE, "bench.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return evaluate.run()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/config")
def config():
    return {"datasets": sim.DATASETS, "strategies": active.STRATEGIES}


@app.get("/api/run")
def run(dataset: str = "overlap", seed: int = 1):
    if dataset not in sim.DATASETS:
        raise HTTPException(400, "Unknown dataset.")
    return sim.run(dataset, 12, max(1, min(int(seed), 9999)))


@app.post("/api/upload")
def upload(b: Upload):
    try:
        names, X, y, _ = parse.parse_csv(b.text[:2_000_000])
    except ValueError as e:
        raise HTTPException(400, str(e))
    seed = max(1, min(int(b.seed), 9999))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    nt = int(len(y) * 0.3)
    te, po = idx[:nt], idx[nt:]
    if y[te].min() == y[te].max() or y[po].min() == y[po].max() or min(y[po].sum(), len(po) - y[po].sum()) < 10:
        raise HTTPException(400, "Each class needs at least 10 rows in the pool and some in the test part.")
    mu, sd = X[po].mean(0), X[po].std(0) + 1e-9
    Xp, Xt = (X[po] - mu) / sd, (X[te] - mu) / sd
    budget = int(min(100, len(po) // 3))
    reps = 8
    out = {k: [] for k in active.STRATEGIES}
    counts = None
    for r in range(reps):
        for k in active.STRATEGIES:
            counts, accs, _ = active.run(k, Xp, y[po], Xt, y[te], budget=budget, seed=seed * 100 + r)
            out[k].append(accs)
    return {"counts": counts, "mean": {k: np.mean(v, 0).tolist() for k, v in out.items()},
            "sd": {k: np.std(v, 0).tolist() for k, v in out.items()}, "reps": reps,
            "note": f"{len(po)} rows as the label pool, {len(te)} held out for testing. Labels are bought up to {budget}. Averages over {reps} random starts.",
            "features": names}


@app.get("/api/benchmark")
def benchmark():
    return _bench()


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
