"""Train the full four-sleeve PPO sweep and report validation and test results."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import subprocess
import sys

import pandas as pd

from .common import CASE_RATES, PROTOCOL, ROOT, SEEDS, WINDOWS, bounds, digest, price_panel


def run_module(module, *args):
    subprocess.run(
        [sys.executable, "-B", "-m", f"src.four_strategy.{module}", *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def train_one(checkpoints, case, window, seed):
    run = checkpoints / case / window / f"seed_{seed}"
    if run.exists():
        files = ["selection.json", "scaler.json", "validation_history.csv",
                 *(f"step_{step}.zip" for step in PROTOCOL["checkpoints"])]
        if not all((run / file).is_file() for file in files):
            raise RuntimeError(f"Incomplete training run in {run}. Move that seed directory before retrying.")
        return "already complete"

    run_module("four_strategy_ppo_train", "--case", case, "--window", window,
               "--seed", seed, "--output", checkpoints)
    return "training complete"


def train_sweep(checkpoints, workers):
    jobs = list(product(CASE_RATES, WINDOWS, SEEDS))
    for case, window in product(CASE_RATES, WINDOWS):
        (checkpoints / case / window).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(train_one, checkpoints, *job): job for job in jobs}
        try:
            for count, future in enumerate(as_completed(pending), start=1):
                case, window, seed = pending[future]
                fee = sum(CASE_RATES[case])
                print(f"[{count}/{len(jobs)}] {fee:.1f} bps | {test_window(window)} | seed {seed} | "
                      f"{future.result()}", flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def test_window(window):
    start, end = map(pd.Timestamp, bounds(window, "test"))
    return f"{start.year}-{(end - pd.Timedelta(days=1)).year}"


def summarize(metrics):
    keys = ["case", "window", "seed"]
    expected = set(product(CASE_RATES, WINDOWS, SEEDS, ("val", "test")))
    actual = list(metrics[[*keys, "period"]].itertuples(index=False, name=None))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Expected one validation row and one test row per sweep run.")

    validation = metrics.loc[metrics["period"].eq("val")].set_index(keys)
    test = metrics.loc[metrics["period"].eq("test")].set_index(keys)
    pairs = test.assign(
        validation_return=validation["total_return"],
        joint_win=(test["total_return"] > test["benchmark"])
        & (validation["total_return"] > validation["benchmark"]),
    )
    order = pd.MultiIndex.from_product([CASE_RATES, WINDOWS], names=keys[:2])
    summary = pairs.groupby(level=keys[:2]).agg(
        mean_validation_return=("validation_return", "mean"),
        mean_test_return=("total_return", "mean"),
        buy_and_hold_test_return=("benchmark", "mean"),
        mean_test_sharpe=("sharpe", "mean"),
        joint_wins=("joint_win", "sum"),
        seeds=("joint_win", "size"),
    ).reindex(order).reset_index()
    summary.insert(2, "fee_bps", summary["case"].map({case: sum(rates) for case, rates in CASE_RATES.items()}))
    summary.insert(3, "test_window", summary["window"].map(test_window))
    return summary


def print_summary(summary):
    table = pd.DataFrame({
        "Fee": summary["fee_bps"].map("{:.1f} bps".format),
        "Test window": summary["test_window"],
        "Mean validation return": summary["mean_validation_return"].map("{:+.2%}".format),
        "Mean test return": summary["mean_test_return"].map("{:+.2%}".format),
        "Buy-and-hold return": summary["buy_and_hold_test_return"].map("{:+.2%}".format),
        "Test Sharpe": summary["mean_test_sharpe"].map("{:.3f}".format),
        "Joint wins": summary["joint_wins"].astype(str) + "/" + summary["seeds"].astype(str),
    })
    print(table.to_string(index=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("terminal", "csv", "both"), default="both",
                        help="Where to write the fee-by-window summary (default: both).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Maximum concurrent training or replay processes (default: 4).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if sys.platform == "win32" and args.workers > 61:
        parser.error("--workers cannot exceed 61 on Windows")

    price_panel()
    output = ROOT / "runs" / "four_strategy"
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    stamp = checkpoints / "protocol.sha256"
    protocol_hash = digest(ROOT / "protocol.json")
    if stamp.exists():
        if stamp.read_text(encoding="utf-8").strip() != protocol_hash:
            parser.error(f"Protocol changed since training started. Move {checkpoints} before retrying.")
    elif any(checkpoints.iterdir()):
        parser.error(f"Cannot verify the protocol for existing checkpoints in {checkpoints}.")
    else:
        stamp.write_text(protocol_hash + "\n", encoding="utf-8")

    momentum = output / "refit_momentum.json"
    manifest = output / "manifest.json"
    train_sweep(checkpoints, args.workers)
    run_module("fit_momentum", "--output", momentum)
    run_module("build_four_strategy_manifest", "--runs", checkpoints, "--momentum", momentum,
               "--output", manifest)
    run_module("four_strategy_backtest", "--manifest", manifest, "--no-check",
               "--workers", args.workers, "--output", output)

    summary = summarize(pd.read_csv(output / "metrics.csv"))
    if args.format in ("terminal", "both"):
        print_summary(summary)
    if args.format in ("csv", "both"):
        path = output / "four_sleeve_summary.csv"
        summary.to_csv(path, index=False)
        print(f"Wrote {len(summary)} fee-by-window rows to {path}.")


if __name__ == "__main__":
    main()
