### 25% momemtnum idea
from argparse import ArgumentParser
from pathlib import Path

from common import (CASE_RATES, ROOT, SEEDS, WINDOWS, bounds, momentum_features, ppo_prices,
                    read_json, softmax, write_json)
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HORIZON = 252
BLOCK = 126
PENALTY = .08


def objective(coefs, x, growth, rate, prior):
    # three momentum signals(63, 126, 252) into one score
    weights = softmax(x @ coefs)

    # fees based on distance from equal weight
    distance = weights - 1 / weights.shape[1]
    expected = (weights * growth).sum(axis=1)
    net_fee_factor = 1 - rate * np.abs(distance).sum(axis=1)

    difference = coefs - prior
    value = -np.log(net_fee_factor * expected).mean() + PENALTY * (difference @ difference) / 2

    # Trace the gradient back from portfolio weights through softmax to the coefficients.
    grad_w = -growth / expected[:, None] + rate * np.sign(distance) / net_fee_factor[:, None]
    grad_score = weights * (grad_w - (weights * grad_w).sum(axis=1, keepdims=True))
    gradient = np.einsum("da,daf->f", grad_score, x) / len(x) + PENALTY * difference

    return value, gradient


def fit(window, rates):
    start, end = bounds(window, "train")
    panel = ppo_prices(window, "train")

    assert panel.index[-1] < pd.Timestamp(end)

    features = momentum_features(np.log(panel))[:-HORIZON]
    growth = panel.to_numpy()[HORIZON:] / panel.to_numpy()[:-HORIZON]
    mask = (panel.index[:-HORIZON] >= start) & np.isfinite(features).all(axis=(1, 2))

    assert panel.index[np.flatnonzero(mask)[-1] + HORIZON] < pd.Timestamp(end)

    x = features[mask]
    growth = growth[mask]
    # Measure forward growth relative to equal-weight buy-and-hold from the same date.
    growth /= growth.mean(axis=1, keepdims=True)
    width = min(BLOCK, len(x))
    prior = np.full(3, .7 / 3)
    models = []
    for seed in SEEDS:
        # do the resample
        rng = np.random.default_rng(seed)
        starts = rng.integers(len(x) - width + 1, size=int(np.ceil(len(x) / width)))
        block = (starts[:, None] + np.arange(width)).ravel()[:len(x)]
        result = minimize(objective, prior, args=(x[block], growth[block], sum(rates) / 10_000, prior),
                          method="L-BFGS-B", jac=True, bounds=[(-.8, 1.)] * len(prior))
        if not result.success:
            raise RuntimeError(result.message)
        models.append(dict(seed=seed, momentum_coefficients=result.x.tolist()))

    return models


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_RATES)
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--output", type=Path, default=ROOT / "refit_momentum.json")
    args = parser.parse_args()

    # if the packaged manifest is there, CHECK our fits against it; if not, just fit and save
    # (the fit is deterministic, so with the same data it gives the same coefficients)
    manifest_path = ROOT / "artifacts/manifest.json"
    expected = None
    if manifest_path.exists():
        reference = read_json(manifest_path)["models"]
        expected = {(r["case"], r["window"], r["seed"]): r["momentum_coefficients"] for r in reference}

    rows = []
    for case in (args.case,) if args.case else CASE_RATES:
        for window in (args.window,) if args.window else WINDOWS:
            for row in fit(window, CASE_RATES[case]):
                if expected is not None:
                    np.testing.assert_allclose(row["momentum_coefficients"], expected[case, window, row["seed"]], atol=1e-9, rtol=0)
                rows.append(dict(case=case, window=window, **row))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, rows)
    print(f"Refit {'and verified ' if expected is not None else ''}{len(rows)} sets of momentum coefficients. Saved to {args.output}.")


if __name__ == "__main__":
    main()