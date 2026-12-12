"""
####
GOAL: havae more buy-and-hold style fixed weights, helps the bear market situation. WORKED

The portfolio = 4 sleeves, each starts with 25% of the money:
    1. static    -> fixed weights = average PPO weights from four_strategy_ppo_train.py
    2. momentum  -> fixed weights from recent 63/126/252-day returns (coefficients from fit_momentum.py)
    3. drawdown  -> fixed weights: assets closer to their 252-day high get more
    4. ppo       -> the PPO agent, trading every 5 days

Run from the project root:
    python -B -m src.four_strategy.four_strategy_backtest
    python -B -m src.four_strategy.four_strategy_backtest --case original --seed 42
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .four_strategy_ppo_rollout import load_checkpoint, rollout
from .common import (CASE_RATES, PROTOCOL, ROOT, SEEDS, TICKERS, WINDOWS, bounds, cross_section, digest,
                    momentum_features, ppo_prices, price_panel, read_json, softmax, write_json)
import numpy as np
import pandas as pd


"""
asset_wealth:
For each asset, how much $1 bought at the start of the period is worth on each day.
    = price on that day / price on the day BEFORE the first date
(the day before = the close we "buy" at, same timing as the env: decide at a close, earn from the next close)

Output shape = (days, 7 assets), e.g. a row [1.02, 0.99, ...] = SPY up 2%, TLT down 1% since the start
"""
def asset_wealth(dates, prices):
    first = prices.index.get_loc(dates[0])                                    # row of the first earning day
    return prices.loc[dates].to_numpy() / prices.iloc[first - 1].to_numpy()  # divide by the close before it


"""
static_sleeve:
Simulate a sleeve that trades ONCE and then holds (used for static, momentum and drawdown).
    - day 0: trade from equal weight (1/7 each) to `weights` -> turnover = sum |weights - 1/7|
    - pay the fee once: rate x turnover (rate = total bps / 10,000)
    - then HOLD the shares: value on each day = sum over assets of weight x asset growth
      (holding shares = weights drift with prices, same as Buy-and-Hold, so no more trading)

Returns:
    value of the sleeve on each day (starts from $1), and the turnover on each day (only day 0 is non-zero)
"""
def static_sleeve(growth, weights, rate):
    turnover = np.zeros(len(growth))
    turnover[0] = np.abs(weights - 1 / len(TICKERS)).sum()                  # the one trade, from 1/7 each
    return (growth * weights).sum(axis=1) * (1 - rate * turnover[0]), turnover   # hold value x (1 - fee)


def prior_values(nav):
    # value at the START of each day = yesterday's value (and 1.0 on the first day)
    # e.g. nav [1.01, 1.03, 1.02] -> [1.00, 1.01, 1.03]
    return np.r_[1., nav[:-1]]


"""
total return: "The total return on a portfolio of investments takes into account both the capital
appreciation on the portfolio, and the income received on the portfolio."
    -> so like final value - 1   (1.37 -> +37%)

Sharpe ratio: "The difference between the returns of the investment and the risk-free return,
divided by the standard deviation of the investment returns."
    -> mean daily return / std of daily returns x sqrt(252=trainingdays)   (ANUALIZED) 

maximum drawdown: "The worst (the maximum) peak to valley loss since the investment's inception." KINDA GET IT 
    -> ours: max over days of (1 - value / highest value so far)
       (0.2 -> at some point it was 20% below its previous high)
"""
def risk_metrics(wealth):
    nav = np.r_[1., wealth]                                  # put the starting $1 in front
    daily = nav[1:] / nav[:-1] - 1                           # daily returns
    drawdowns = 1 - nav / np.maximum.accumulate(nav)         # how far below the running peak, each day
    return float(wealth[-1] - 1), float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)), float(drawdowns.max())




def replay_model(job):
    record, scaler = job            #
    case, window = record["case"], record["window"]

    rates = CASE_RATES[case] #added CASE_RATES
    fee_bps = sum(rates)
    rate = fee_bps / 10_000

    # -load the PPO checkpoint, and check it is EXACTLY the saved one (fingerprint + training step)
    checkpoint = ROOT / record["checkpoint"]
    assert digest(checkpoint) == record["sha256"]
    model = load_checkpoint(checkpoint)
    assert model.num_timesteps == record["step"]

    #HELLPPPP?
    panel = price_panel()
    log_prices = np.log(panel)
    momentum = momentum_features(log_prices)          # (days, 7 assets, 3) = 63/126/252-day log returns, ranked across assets
    drawdown = cross_section((log_prices - log_prices.rolling(252).max()).to_numpy())   # distance from 252-day high, ranked across assets

    results = []
    shares = PROTOCOL["starting_sleeve_shares"]      



    # Run the model
    for period in ("val", "test"):
        # 1. PPO sleeve: run the agent through the period 

        ## TRY LIMITING PPO transaction cost amount! LIMIT TO 20% ? YES WORKS
        path, _ = rollout(model, ppo_prices(window, period), bounds(window, period), scaler, rates)
        dates = pd.DatetimeIndex(path.date)           # the earning days of the period

        # the static sleeves decide ONCE, at the close BEFORE the first earning day (no look-ahead)
        signal_row = panel.index.get_loc(dates[0]) - 1

        # growth of $1 in each asset over the period -> used by the 3 static sleeves and the benchmark
        growth = asset_wealth(dates, panel)

        # benchmark = Buy-and-Hold equal weight: average of the 7 asset's growth (no trading, no fees)
        hold_return, hold_sharpe, _ = risk_metrics(growth.mean(axis=1))

        # 2. momentum sleeve: score per asset = 3 signals x 3 fitted coefficients, summed
        momentum_scores = (momentum[signal_row] * np.asarray(record["momentum_coefficients"])).sum(axis=1)

        # weights of the 3 sleeves that trade once and then hold - ADD REFERENCES
        static_weights = {
            "static": np.array(record["static_weights"]),           # average PPO weights on training data
            "momentum": softmax(momentum_scores),                    # scores -> weights (positive, sum to 1)
            "drawdown": softmax(np.tanh(drawdown[signal_row])),      # tanh keeps scores in [-1, 1], then softmax
        }

        # simulate each sleeve: name -> (value each day, turnover each day)
        sleeves = {name: static_sleeve(growth, weights, rate) for name, weights in static_weights.items()}
        sleeves["ppo"] = (path.wealth.to_numpy(), path.turnover.to_numpy())

        wealth = sum(shares[name] * nav for name, (nav, _) in sleeves.items())

        # amount traded each day, in $ of the WHOLE portfolio:
        # share x sleeve value at the start of the day x that sleeve's turnover, summed over sleeves
        traded = sum(shares[name] * prior_values(nav) * turnover for name, (nav, turnover) in sleeves.items())

        total_return, sharpe, max_drawdown = risk_metrics(wealth)

        results.append(dict(case=case, window=window, period=period, seed=record["seed"], selected_step=record["step"],
                            fee_bps=fee_bps, total_return=total_return, sharpe=sharpe, max_drawdown=max_drawdown,
                            daily_turnover=float((traded / prior_values(wealth)).mean()),   # traded as a fraction of the portfolio, averaged
                            benchmark=hold_return,
                            benchmark_sharpe=hold_sharpe, win=total_return > hold_return,   # win = beat Buy-and-Hold on return
                            fees=float(rate * traded.sum()),                                # total fees paid, in $ (of the starting $1)
                            ppo_return=float(path.wealth.iloc[-1] - 1),                     # PPO sleeve ALONE, for comparison
                            ppo_daily_turnover=float(path.turnover.mean())))
    return results



# Pick parameters for the PPO
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_RATES)
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--workers", type=int, default=4)                 # how many checkpoints to run at the same time
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")

    # which manifest to replay: the packaged one (default), or one we built from our own training
    # e.g. --manifest retrained/manifest.json (made by build_four_strategy_manifest.py)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifest.json")

    # --no-check: skip comparing with expected/metrics.csv
    # (use it for retrained models: new training will not match the published numbers to 1e-10)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    # manifest.json lists every selected checkpoint (+ its static weights, momentum coefficients, ...) and the scalers
    manifest = read_json(ROOT / args.manifest)

    filters = {name: getattr(args, name) for name in ("case", "window", "seed") if getattr(args, name) is not None}

    # one job per checkpoint that matches the filters: (its record, the scaler of its window)
    jobs = [(row, manifest["scalers"][row["window"]]) for row in manifest["models"]
            if all(row[name] == value for name, value in filters.items())]
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # run the jobs in parallel; each returns 2 rows (val, test) -> flatten into one list
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for pair in pool.map(replay_model, jobs) for row in pair]

    keys = ["case", "window", "period", "seed"]
    output = pd.DataFrame(rows).sort_values(keys)

    # ---- VERIFY against the saved results (skipped with --no-check)
    if not args.no_check:
        reference = pd.read_csv(ROOT / "expected/metrics.csv")
        match = output.merge(reference, on=keys, suffixes=("", "_ref"), validate="one_to_one")   # line up each row with its saved twin
        assert len(match) == len(output) == 2 * len(jobs)                                        # nothing missing, nothing extra

        #these must be EXACTLY equal
        for column in ("selected_step", "win"):
            np.testing.assert_array_equal(match[column], match[f"{column}_ref"])

        #these must match to 1e-10 (tiny float differences only)
        fields = ("total_return", "sharpe", "max_drawdown", "daily_turnover", "benchmark", "benchmark_sharpe",
                  "fees", "ppo_return", "ppo_daily_turnover")
        for column in fields:
            np.testing.assert_allclose(match[column], match[f"{column}_ref"], atol=1e-10, rtol=0, err_msg=column)

    args.output.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output / "metrics.csv", index=False)
    if args.no_check:
        print(f"Replayed {len(output)} seed-by-split rows from {len(jobs)} checkpoints (not compared). Saved to {args.output}.")
    else:
        write_json(args.output / "verification.json", dict(checkpoints=len(jobs), verified_rows=len(output), tolerance=1e-10))
        print(f"Verified {len(output)} seed-by-split rows from {len(jobs)} packaged checkpoints.")


if __name__ == "__main__":
    main()
