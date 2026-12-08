"""Benchmark: balanced accuracy at 20, 50 and 100 labels, plus the paired gain over random with its standard error."""
import json
import os

import numpy as np

from . import sim

REPEATS = 100
AT = [20, 50, 100]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.json")


def run(repeats=REPEATS):
    res = {}
    for name in sim.DATASETS:
        c = sim.curves(name, repeats, 77)
        idx = [c["counts"].index(a) for a in AT]
        raw = {k: np.array(v) for k, v in c["raw"].items()}
        entry = {}
        for k, v in raw.items():
            entry[k] = {"mean": [float(v[:, i].mean()) for i in idx]}
            if k != "random":
                d = v - raw["random"]
                entry[k]["gain"] = [float(d[:, i].mean()) for i in idx]
                entry[k]["gain_se"] = [float(d[:, i].std(ddof=1) / np.sqrt(repeats)) for i in idx]
        res[name] = entry
    return {"repeats": repeats, "at": AT, "by_dataset": res}


if __name__ == "__main__":
    with open(OUT, "w") as fh:
        json.dump(run(), fh)
    print("wrote", OUT)
