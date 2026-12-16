"""Replay the bundled portfolio models on sample data.

Run `python -B demo.py` from the repository root after installing the
dependencies in requirements.txt. The demo prints validation and test
metrics for one four-sleeve model and test metrics for PPO, SAC, and DQN.
"""

import pandas as pd
from stable_baselines3 import DQN, PPO, SAC

from src.data import config
from src.four_strategy.common import ROOT, read_json
from src.four_strategy.four_strategy_backtest import replay_model
from src.vanilla.vanilla_evaluation import evaluate
from src.vanilla.vanilla_portfolio_env import DiscretePortfolioEnv, PortfolioEnv


def main():
    manifest_path = ROOT / "runs/four_strategy/manifest.json"
    manifest = read_json(manifest_path)
    record = next(
        model for model in manifest["models"]
        if (model["case"], model["window"], model["seed"]) == ("original", "original", 42)
    )
    scaler = manifest["scalers"][record["window"]]
    results = [
        {"model": "Four-sleeve PPO", **metrics}
        for metrics in replay_model((record, scaler))
    ]

    price_path = config.PROCESSED_DATA_DIR / "test_prices.csv"
    prices = pd.read_csv(price_path, index_col=0, parse_dates=True)
    models = (
        ("PPO", PPO, PortfolioEnv, "runs/ppo/20261212-013711-880925/ppo_best.zip"),
        ("SAC", SAC, PortfolioEnv, "runs/sac/20261212-014033-097205/sac_best.zip"),
        ("DQN", DQN, DiscretePortfolioEnv, "runs/dqn/20261212-013907-462369/dqn_best.zip"),
    )
    for name, algorithm, env_class, checkpoint in models:
        model = algorithm.load(ROOT / checkpoint, device="cpu")
        metrics, _ = evaluate(
            model, env_class(prices, *config.TEST_SPLIT), PortfolioEnv(prices, *config.TEST_SPLIT)
        )
        results.append({"model": name, "period": "test", **metrics})

    print(f"Four-sleeve input: {manifest_path.relative_to(ROOT).as_posix()}")
    print(f"  Original split, seed 42, 10 bps, checkpoint step {record['step']:,}")
    print("  Prices: data/val.csv and data/test.csv, with history from data/train.csv")
    print(f"Standalone input: {price_path.relative_to(ROOT).as_posix()} and the saved PPO, SAC, and DQN ZIPs")
    print("\nSample results (validation 2019-2020, test 2021-2025)")

    columns = {
        "model": "Model",
        "period": "Split",
        "total_return": "Net return",
        "benchmark": "Buy-and-hold",
        "sharpe": "Sharpe",
        "max_drawdown": "Max drawdown",
    }
    table = pd.DataFrame(results)[list(columns)].rename(columns=columns)
    table["Split"] = table["Split"].map({"val": "Validation", "test": "Test"})
    print(table.to_string(index=False, formatters={
        "Net return": "{:+.2%}".format,
        "Buy-and-hold": "{:+.2%}".format,
        "Sharpe": "{:.3f}".format,
        "Max drawdown": "{:.2%}".format,
    }))


if __name__ == "__main__":
    main()
