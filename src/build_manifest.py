"""Build a manifest.json from our own training output, so replay.py can use retrained models.

build_manifest.py:
replay.py needs ONE file (a manifest) that lists every run with:
    case, window, seed, selected step, checkpoint path + fingerprint, static weights, momentum coefficients
plus one scaler (training mean/std) per window.

Training does not write that file, it writes pieces:
    train_ppo.py    -> retrained/<case>/<window>/seed_<N>/selection.json, scaler.json, step_<X>.zip
    fit_momentum.py -> refit_momentum.json  (momentum coefficients for every case, window, seed)
This script glues the pieces together into the same format as artifacts/manifest.json.

use this (from the package folder):
    python -B src/train_ppo.py --case original --window original --seed 42     (repeat for the runs you want)
    python -B src/fit_momentum.py
    python -B src/build_manifest.py
    python -B src/replay.py --manifest retrained/manifest.json --no-check

Only the runs that were actually trained go into the manifest, so you can start with a few seeds.
"""
from argparse import ArgumentParser
from pathlib import Path

from common import ROOT, digest, read_json, write_json


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "retrained")                 # where train_ppo.py saved the runs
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

        # the selected checkpoint, and check it is the same file train_ppo.py picked (same fingerprint)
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
        raise SystemExit(f"No trained runs found in {args.runs}. Run train_ppo.py first.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(scalers=scalers, models=models))
    print(f"Wrote {args.output} with {len(models)} runs and {len(scalers)} window scalers.")


if __name__ == "__main__":
    main()
