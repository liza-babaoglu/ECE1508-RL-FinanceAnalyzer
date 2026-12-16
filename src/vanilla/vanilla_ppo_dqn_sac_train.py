# use this:
# python -m src.vanilla.vanilla_ppo_dqn_sac_train --algo ppo
# python -m src.vanilla.vanilla_ppo_dqn_sac_train --algo sac
# python -m src.vanilla.vanilla_ppo_dqn_sac_train --algo dqn

import argparse
from datetime import datetime
import json
from pathlib import Path
import pandas as pd
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from ..data import config
from .vanilla_evaluation import evaluate, run_model_record
from .vanilla_portfolio_env import DiscretePortfolioEnv, PortfolioEnv

TIMESTEPS = 100000
SEED = 42


class TrainingProgress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 5000 == 0:
            print(f"Training steps: {self.num_timesteps:,}/{TIMESTEPS:,}", flush=True)
        return True


class ValidationCheckpoints(BaseCallback):
    def __init__(self, env_class, val_prices, run_dir, steps):
        super().__init__()
        self.env_class = env_class
        self.val_prices = val_prices
        self.run_dir = run_dir
        self.steps = set(steps)
        self.history = []

    def _save_and_score(self):
        step = self.num_timesteps
        val_env = self.env_class(self.val_prices, *config.VAL_SPLIT)
        daily = run_model_record(val_env, self.model)
        validation_return = float(daily["nav"].iloc[-1] - 1.0)

        checkpoint = Path("checkpoints") / f"step_{step}.zip"
        self.model.save(self.run_dir / checkpoint)
        self.history.append({
            "step": step,
            "validation_return": validation_return,
            "checkpoint": checkpoint.as_posix(),
        })
        pd.DataFrame(self.history).to_csv(
            self.run_dir / "validation_history.csv", index=False
        )
        print(f"Checkpoint {step:,}: validation return {validation_return:+.4%}", flush=True)

    def _on_training_start(self):
        self._save_and_score()

    def _on_rollout_start(self):
        # The previous rollout's training updates are complete at this point.
        if self.num_timesteps > 0 and self.num_timesteps in self.steps:
            self._save_and_score()

    def _on_training_end(self):
        self._save_and_score()

    def _on_step(self):
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "dqn", "sac"], default="ppo")
    args = ap.parse_args()

    prices_dir = config.PROCESSED_DATA_DIR
    train_prices = pd.read_csv(prices_dir / "train_prices.csv", index_col=0, parse_dates=True)
    val_prices = pd.read_csv(prices_dir / "val_prices.csv", index_col=0, parse_dates=True)

    # Training env: random 252-day episodes inside 2008-2018
    # PPO/SAC: continuous weights (PortfolioEnv), DQN: discrete portfolio choices
    env_class = DiscretePortfolioEnv if args.algo == "dqn" else PortfolioEnv

    # instead of hardcoding  num_trading_days=252 use config.TRADING_DAYS_PER_YEAR
    # instead of hardcoding "2008-01-01", "2019-01-01",
    start_date, end_date = config.TRAIN_SPLIT     # ("2008-01-01", "2019-01-01")

    train_env = env_class(train_prices, start_date, end_date, episode_mode="random", num_trading_days=config.TRADING_DAYS_PER_YEAR)

    if args.algo == "ppo":
        model = PPO("MlpPolicy", train_env, seed=SEED, device="cpu")
    elif args.algo == "dqn":
        model = DQN("MlpPolicy", train_env, seed=SEED, device="cpu",
                    buffer_size=100000, learning_starts=1000, exploration_fraction=0.2)
    else:
        model = SAC("MlpPolicy", train_env, seed=SEED, device="cpu",
                    buffer_size=100000, learning_starts=1000)

    with (config.PROJECT_ROOT / "protocol.json").open(encoding="utf-8") as file:
        checkpoint_steps = json.load(file)["checkpoints"]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = config.PROJECT_ROOT / "runs" / args.algo / timestamp
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    selector = ValidationCheckpoints(env_class, val_prices, run_dir, checkpoint_steps)

    print(f"Started training {args.algo.upper()} ...")
    model.learn(total_timesteps=TIMESTEPS, callback=[TrainingProgress(), selector])
    trained_steps = model.num_timesteps
    expected_steps = sorted({0, trained_steps, *(step for step in checkpoint_steps if step < trained_steps)})
    recorded_steps = [row["step"] for row in selector.history]
    if recorded_steps != expected_steps:
        raise RuntimeError(f"Expected checkpoints {expected_steps}, got {recorded_steps}.")

    best = max(selector.history, key=lambda row: (row["validation_return"], -row["step"]))
    best_model = type(model).load(run_dir / best["checkpoint"], device="cpu")
    model_path = run_dir / f"{args.algo}_best"
    best_model.save(model_path)
    print(f"Selected step {best['step']:,}: validation return {best['validation_return']:+.4%}")
    print(f"Saved to {model_path}.zip")

    # Only load the test split once validation-based selection is complete.
    test_prices = pd.read_csv(prices_dir / "test_prices.csv", index_col=0, parse_dates=True)
    splits = (
        ("train", train_prices, config.TRAIN_SPLIT),
        ("val", val_prices, config.VAL_SPLIT),
        ("test", test_prices, config.TEST_SPLIT),
    )
    rows = []
    for period, prices, dates in splits:
        metrics, daily = evaluate(
            best_model, env_class(prices, *dates), PortfolioEnv(prices, *dates)
        )
        daily.to_csv(f"{model_path}_{period}_daily.csv", index=False)
        rows.append({
            "algo": args.algo,
            "period": period,
            "seed": SEED,
            "training_steps": trained_steps,
            "selected_step": best["step"],
            "selection_validation_return": best["validation_return"],
            **metrics,
        })

    results = pd.DataFrame(rows)
    metrics_path = f"{model_path}_metrics.csv"
    results.to_csv(metrics_path, index=False)
    print(results.to_string(index=False))
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()


# Started training PPO ...
# Saved to runs/ppo/ppo_20261104-2205.zip
# PPO validation final value: 0.833 
# this is pretty low, it says we lost money... maybe because of the validation set being during the covid crash? or we need more training... 

### ran baselines on validation years -- check baselines_classes
# PPO  did worse than doing nothing (Buy-and-Hold) and worse than random. The current PPO hasn’t learned a useful strategy.

