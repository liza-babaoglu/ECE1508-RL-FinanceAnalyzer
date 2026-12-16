"""Recreate the PPO checkpoint grid and static allocation for one seed and fold."""
from argparse import ArgumentParser
from pathlib import Path

from .four_strategy_ppo_rollout import environment, load_checkpoint, rollout, torch
from .common import CASE_RATES, PROTOCOL, ROOT, SEEDS, WINDOWS, bounds, digest, ppo_prices, write_json
from .four_strategy_ppo_feature_env import fit_scaler
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import pandas as pd


class Validate(BaseCallback):
    def __init__(self, prices, dates, scaler, rates, output):
        super().__init__()
        self.prices = prices
        self.dates = dates
        self.scaler = scaler
        self.rates = rates
        self.output = output
        self.history = []

    # A func that validate the model
    def snapshot(self):
        step = self.num_timesteps
        with torch.random.fork_rng(devices=[]):
            path, _ = rollout(self.model, self.prices, self.dates, self.scaler, self.rates, partial=False)
        self.history.append(dict(step=step, total_return=float(path.wealth.iloc[-1] - 1)))
        self.model.save(self.output / f"step_{step}.zip")
        pd.DataFrame(self.history).to_csv(self.output / "validation_history.csv", index=False)

    def _on_training_start(self):
        self.snapshot()

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps in PROTOCOL["checkpoints"]:
            self.snapshot()

    def _on_training_end(self):
        self.snapshot()

    def _on_step(self):
        return True


def main():

    
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASE_RATES)
    parser.add_argument("--window", required=True, choices=WINDOWS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "retrained")
    args = parser.parse_args()
    output = args.output / args.case / args.window / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)


    # prepare the data
    rates = CASE_RATES[args.case]
    training = ppo_prices(args.window, "train")
    validation = ppo_prices(args.window, "val")
    train_dates = bounds(args.window, "train")
    val_dates = bounds(args.window, "val")
    scaler = fit_scaler(training, *train_dates)
    write_json(output / "scaler.json", scaler)


    # Call the model to be train on the training set
    model = PPO("MlpPolicy", environment(training, train_dates, scaler, rates, training=True),
                seed=args.seed, device="cpu", policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                activation_fn=torch.nn.Tanh, log_std_init=PROTOCOL["ppo_log_std_init"]), **PROTOCOL["ppo"])
    
    
    # Validate the model at checkpoints
    callback = Validate(validation, val_dates, scaler, rates, output)
    model.learn(total_timesteps=PROTOCOL["ppo_training_target"], callback=callback)

    assert [item["step"] for item in callback.history] == PROTOCOL["checkpoints"]


    # NOTE: Select the best mode, currently use "Total-return"
    selected = max(callback.history, key=lambda row: (row["total_return"], -row["step"]))
    checkpoint = output / f"step_{selected['step']}.zip"

    # Run the loaded model on the training set to get the weights
    _, daily_targets = rollout(load_checkpoint(checkpoint), training, train_dates, scaler, rates)
    weights = daily_targets.mean(axis=0)

    # NOTE: The policy says that some weights will be static, so we have to save them.
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-12, rtol=0)
    write_json(output / "selection.json", dict(case=args.case, window=args.window, seed=args.seed,
                                             step=selected["step"], validation_return=selected["total_return"],
                                             sha256=digest(checkpoint), static_weights=weights.tolist()))
    print(f"Recreated the checkpoint grid and selected step {selected['step']}. Results saved to {output}.")


if __name__ == "__main__":
    main()
