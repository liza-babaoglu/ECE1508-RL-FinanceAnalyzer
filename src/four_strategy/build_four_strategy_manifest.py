"""Build a manifest.json for four_strategy_backtest.py to use retrained models.

four_strategy_backtest.py reads a manifest that lists every run with:
    case, window, seed, selected step, checkpoint path + fingerprint, static weights, momentum coefficients
plus one scaler (training mean/std) per window.

Training does not write that file, it writes pieces:
    four_strategy_ppo_train.py -> retrained/<case>/<window>/seed_<N>/selection.json, scaler.json, step_<X>.zip
    fit_momentum.py -> refit_momentum.json  (momentum coefficients for every case, window, seed)
This script glues the pieces together into the same format as artifacts/manifest.json.

use this (from the package folder):
    python -B -m src.four_strategy.four_strategy_ppo_train --case original --window original --seed 42
    python -B -m src.four_strategy.fit_momentum
    python -B -m src.four_strategy.build_four_strategy_manifest
    python -B -m src.four_strategy.four_strategy_backtest --manifest retrained/manifest.json --no-check

Only the runs that were actually trained go into the manifest, so you can start with a few seeds.
"""
from argparse import ArgumentParser
from pathlib import Path

from .common import ROOT, digest, read_json, write_json


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "retrained")                 # where four_strategy_ppo_train.py saved the runs
    parser.add_argument("--momentum", type=Path, default=ROOT / "refit_momentum.json")   # what fit_momentum.py saved
    parser.add_argument("--output", type=Path, default=ROOT / "retrained/manifest.json")
    args = parser.parse_args()

    # momentum coefficients, looked up by (case, window, seed)
    momentum = {(r["case"], r["window"], r["seed"]): r["momentum_coefficients"] for r in read_json(args.momentum)}

    models, scalers = [], {}
    # one folder per trained run: retrained/<case>/<window>/seed_<N>/selection.json
    for selection_path in sorted(args.runs.glob("*/*/seed_*/selection.json")):
        run = selection_path.parent
        selection = read_json(selection_path)
        case, window, seed = selection["case"], selection["window"], selection["seed"]

        # Check that the checkpoint matches the fingerprint recorded during training.
        checkpoint = run / f"step_{selection['step']}.zip"
        assert digest(checkpoint) == selection["sha256"], f"checkpoint changed since training: {checkpoint}"

        # the scaler only depends on the window (same training dates), so every run of a window must agree
        scaler = read_json(run / "scaler.json")
        if window in scalers:
            assert scalers[window] == scaler, f"different scalers for window {window}"
        scalers[window] = scaler

        if (case, window, seed) not in momentum:
            raise KeyError(f"no momentum coefficients for {case} / {window} / seed {seed}: run fit_momentum.py first")

        # same fields, same format as artifacts/manifest.json
        models.append(dict(case=case, window=window, seed=seed, step=selection["step"],
                           static_weights=selection["static_weights"],
                           momentum_coefficients=momentum[case, window, seed],
                           checkpoint=checkpoint.resolve().relative_to(ROOT).as_posix(),   # path relative to the package folder
                           sha256=selection["sha256"]))

    if not models:
        raise SystemExit(f"No trained runs found in {args.runs}. Run four_strategy_ppo_train.py first.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(scalers=scalers, models=models))
    print(f"Wrote {args.output} with {len(models)} runs and {len(scalers)} window scalers.")


if __name__ == "__main__":
    main()
