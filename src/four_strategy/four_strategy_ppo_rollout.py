# Define how to run the new-PPO model

import os

# Each parallel replay worker gets one compute thread.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from .common import PROTOCOL
from .four_strategy_ppo_feature_env import FeatureEnv

torch.set_num_threads(1)

# Create the env for the new PPO
def environment(prices, dates, scaler, rates, training=False):
    commission, slippage = rates
    # Training will use a year of trading session for each episode.
    return FeatureEnv(prices, *dates, scaler=scaler, episode_mode="random" if training else "full",
                      num_trading_days=252 if training else None, action_score_scale=PROTOCOL["ppo_action_scale"],
                      window_size=30, commission_bps=commission, slippage_bps=slippage,
                      include_cash=False, cash_return_pa=0., observation_return_scale=100., reward_scale=100.)


def rollout(model, prices, dates, scaler, rates, partial=True):
    env = environment(prices, dates, scaler, rates)
    observation, _ = env.reset(seed=0)
    rows, weights = [], []
    interval = PROTOCOL["ppo_replay_interval"]
    fraction = PROTOCOL["ppo_replay_fraction"] # 20% is HERE 


    while True:

        # NOTE:Move fraction% towards target in 5-day intervals. Othedays only hold.
        if partial:
            #if not reblance day, holding requires no trades
            current = env.current_weights.copy()
            target = current
            if env.current_step % interval == 0:
                action, _ = model.predict(observation, deterministic=True)
                # On rebalance days, move towards target weights for certain proportion
                target = (1 - fraction) * current + fraction * env._action_to_weights(action)
            observation, _, terminal, truncated, info = env._step_weights(target)

        # NOTE: Move everyday
        else:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminal, truncated, info = env.step(action)

            
        rows.append((info["date"], info["portfolio_value"], info["turnover_ratio"], info["transaction_cost"]))
        weights.append(info["target_weights"])
        if terminal or truncated:
            break
    path = pd.DataFrame(rows, columns=["date", "wealth", "turnover", "fees"])
    # fee is  based on portfolio value and turnover
    previous = path.wealth.shift(fill_value=1.)
    np.testing.assert_allclose(path.fees, sum(rates) / 10_000 * previous * path.turnover, atol=1e-12, rtol=0)
    if partial:
        # check if the turnover is zero?
        np.testing.assert_allclose(path.loc[np.arange(len(path)) % interval != 0, "turnover"], 0, atol=1e-12, rtol=0)
    return path, np.asarray(weights)


def load_checkpoint(path):
    return PPO.load(path, device="cpu")
