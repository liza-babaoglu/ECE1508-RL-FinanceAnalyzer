import numpy as np
import pandas as pd
import gymnasium as gym
from .four_strategy_portfolio_env import PortfolioEnv


"""
NEW IDEA!! too much info so trying JUST 30day return?

features:
Instead of giving the agent the raw last 30 days of returns (like four_strategy_portfolio_env.py does),

    1. 5-day return    = prices / prices 5 days ago  - 1   (last week)
    2. 20-day return   = prices / prices 20 days ago - 1   (last month)
    3. 60-day return   = prices / prices 60 days ago - 1   (last ~3 months)
    4. 20-day volatility = std of the last 20 daily returns (how bumpy it has been)
    5. drawdown from the 60-day high = prices / max of last 60 days - 1   (0 = at the high, -0.1 = 10% below it)

Output shape = (number of days, 5 features x 7 assets) = (days, 35)
Columns are grouped by FEATURE, not by asset: AI CONFIRMED!
    [5d return for all 7 assets, 20d return for all 7, 60d return for all 7, vol for all 7, drawdown for all 7]

Row j only uses prices up to and including day j -> no future information.

7 x 5 + 7 current = 42 input instead of everyday
"""
def features(prices):
    return np.column_stack(
        [(prices / prices.shift(k) - 1).to_numpy() for k in [5, 20, 60]]               # features 1-3: 5, 20, 60-day returns
        + [prices.pct_change(fill_method=None).rolling(20).std(ddof=1).to_numpy(),     # feature 4: 20-day volatility
           (prices / prices.rolling(60).max() - 1).to_numpy()])                        # feature 5: drawdown from the 60-day high


def fit_scaler(prices, start, end):
    ##The mean and std are computed ONLY on the decision days inside [start, end) (the training period),    
    # so nothing from validation or test leaks into the scaling
    first = prices.index.searchsorted(start)   # row of the first return-earning day in the period
    last = prices.index.searchsorted(end)      # row of the first day AFTER the period

    # Why first-1 : last-1 ?
    # searchsorted(start) = first day that EARNS a return in the period.
    # The decision for that day is made one row earlier (at the previous close), and the
    # observation uses that earlier row (see _get_observation below). So the decision rows are
    # first-1, ..., last-2, i.e. the slice [first-1 : last-1].
    x = features(prices)[first - 1:last - 1]   # features on the decision days only
    assert np.isfinite(x).all()                # no NaN: there must be >= 60 days of history before start
    return dict(mean=x.mean(axis=0).tolist(),
                std=np.maximum(x.std(axis=0), 1e-8).tolist(),
                rows=len(x))











class FeatureEnv(PortfolioEnv):
    def __init__(self, *args, scaler, **kwargs):
        super().__init__(*args, **kwargs)              # build the normal PortfolioEnv first

        self.market = features(self.prices)            # all 35 features for every day, computed once
        self.mean = np.asarray(scaler['mean'])         # training mean, one per feature
        self.std = np.asarray(scaler['std'])           # training std, one per feature

        # HERE 
        self.observation_size = 42
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(42,), dtype=np.float32)

    def _get_observation(self):
        # current_trading_row = the day whose return we are about to EARN,
        # so j = the row before it = today's close, the day we make the decision on
        j = self.current_trading_row - 1
        x = self.market[j]                             # todays 35 features (only past prices -> no look-ahead)
        assert np.isfinite(x).all()                    # nan means not enough history before this day

        # standardize with the TRAINING mean/std, clip extreme days to [-5, 5], then add the current weights
        return np.r_[np.clip((x - self.mean) / self.std, -5, 5), self.current_weights].astype(np.float32)
