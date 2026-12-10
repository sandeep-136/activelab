# LabelBudget

If you can only label 100 examples, which 100? LabelBudget compares three ways to choose the next label, random, uncertainty sampling and committee disagreement, as the labelling budget grows, with accuracy measured on held-out data. Use simulated problems or paste your own CSV.

Live demo: https://activelab-489w.onrender.com (free hosting, the first load after idle can take up to a minute)

![Learning curves on a phone](docs/mobile-chart.png)

## What is in it

- Pool-based active learning loop, NumPy only: logistic regression fitted by Newton steps (ridge-penalised, bias not penalised), labels bought five at a time from a starting set of 10 (5 per class).
- Strategies: random; uncertainty (predicted probability closest to 50%); committee disagreement (variance across 5 bootstrap models).
- Four simulated problems: well separated, overlapping classes, 5% positives, 15% wrong labels. Two informative features plus three noise features.
- Metric: balanced accuracy (average of the two class recalls) at a 50% cut-off, on a separate test set.
- A box to paste your own CSV: 30% is held out, the rest is the pool, averaged over 8 random starts.

## Benchmark (generated data)

Gain over random labelling in balanced accuracy, percentage points, plus or minus one standard error of the paired difference. 100 random draws per setting. Regenerate with `python -m app.evaluate`.

| Setting | Strategy | 20 labels | 50 labels | 100 labels |
|---|---|---|---|---|
| Easy, well separated | Random (level) | 86.4% | 89.1% | 90.2% |
| | Uncertainty (gain) | +0.9 ± 0.4 | +0.9 ± 0.2 | +0.6 ± 0.1 |
| | Committee (gain) | +0.9 ± 0.4 | +1.1 ± 0.2 | +0.6 ± 0.1 |
| Classes overlap | Random (level) | 64.3% | 67.7% | 69.4% |
| | Uncertainty (gain) | +0.4 ± 0.5 | +0.2 ± 0.4 | +0.2 ± 0.2 |
| | Committee (gain) | +1.0 ± 0.6 | +1.4 ± 0.3 | +0.9 ± 0.2 |
| Rare positives (5%) | Random (level) | 78.2% | 72.3% | 70.1% |
| | Uncertainty (gain) | -3.8 ± 0.7 | -3.1 ± 0.5 | -0.9 ± 0.5 |
| | Committee (gain) | +0.2 ± 0.7 | -0.1 ± 0.7 | -0.2 ± 0.5 |
| 15% wrong labels | Random (level) | 77.8% | 82.2% | 85.5% |
| | Uncertainty (gain) | +1.5 ± 0.8 | +3.0 ± 0.6 | +2.1 ± 0.3 |
| | Committee (gain) | +0.6 ± 0.8 | +2.9 ± 0.6 | +2.4 ± 0.3 |

What it shows in this setup:

- Gains over random are small, around one point, and some are within noise.
- Committee disagreement gave a clear gain on overlapping classes at 50 labels (+1.4 ± 0.3).
- Uncertainty sampling did worse than random with rare positives at 20 labels (-3.8 ± 0.7). Committee disagreement did not.
- With 15% wrong labels, both active strategies beat random at 50 and 100 labels here. That is one simulated noise model, not a general result.
- With rare positives, balanced accuracy for all strategies falls as labels arrive, because a 50% cut-off leans toward the majority class.

## Limits

- Simulated data, a linear model, and a start with 5 labels per class, which real projects often cannot get.
- One model and one batch size. Other models and cut-offs would change the picture.
- Curves on screen average 12 random starts, so a single project would see more spread.

## Run it

```
pip install -r requirements-dev.txt
python -m app.evaluate
uvicorn app.main:app --port 8000
pytest
```

13 tests cover the Newton fit (gradient at the optimum), balanced accuracy, budget and no repeated labels for every strategy, a balanced start, determinism per seed, uncertainty sampling choosing points nearer the boundary than random, the label-noise rate, CSV validation and the API.

A project by Sandeep Sagar
