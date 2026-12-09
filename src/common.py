# common usage for the other files

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # AI helped


# ------------------------------------------------------------------ 1. file helpers

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    # allow_nan=False -> crash instead of silently saving NaN; the "\n" keeps a newline at the end of the file
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path): # AI added!
    # SHA-256 fingerprint of a file: if even one number in the CSV changes, the fingerprint changes
    return sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ 2. experiment settings

"""
Xiwei
    windows     -> the date boundaries of each train/val/test window
    fee_cases   -> the transaction cost cases (commission, slippage)
    seeds       -> which random seeds to run
    tickers     -> the 7 assets, in order

TODO: we need to add like a file to have these info somewhere, protocol?
"""

# AI help organized
PROTOCOL = read_json(ROOT / "protocol.json")
WINDOWS = PROTOCOL["windows"]
CASE_RATES = PROTOCOL["fee_cases"]
SEEDS = PROTOCOL["seeds"]
TICKERS = PROTOCOL["tickers"]


# ------------------------------------------------------------------ 3. loading prices

"""
read_prices:
Load data/<split>.csv (split = "train", "val" or "test") and check it is the EXACT data we expect:
    - fingerprint matches protocol.json -> nobody is using a re-downloaded or edited CSV
    - columns are exactly our 7 tickers, in order
    - dates are unique and sorted
"""
def read_prices(split):
    path = ROOT / "data" / f"{split}.csv"
    if digest(path) != PROTOCOL["data_sha256"][path.name]:
        raise ValueError(f"Price snapshot does not match its packaged hash: {path.name}")
    prices = pd.read_csv(path, index_col=0, parse_dates=True)   # index_col=0: Date = row labels, parse_dates: real dates
    assert list(prices.columns) == TICKERS and prices.index.is_unique
    assert prices.index.is_monotonic_increasing
    return prices


"""
price_panel:
Glue the split CSVs into ONE continuous price table, from train up to `through`.
    through="val"  -> train + val
    through="test" -> train + val + test (default)

Each split CSV starts with some look-back days that are also the last days of the previous split,
so the files OVERLAP. We check the overlapping rows are identical (same prices), then glue and
drop the duplicated dates.
"""
def price_panel(through="test"):
    splits = ("train", "val", "test")
    frames = [read_prices(split) for split in splits[:splits.index(through) + 1]]   
    for earlier, later in zip(frames, frames[1:]):                                   
        overlap = earlier.index.intersection(later.index)                            
        pd.testing.assert_frame_equal(earlier.loc[overlap], later.loc[overlap], check_freq=False)
    panel = pd.concat(frames)
    return panel.loc[~panel.index.duplicated()]   # keep the first copy of each overlapping date



def bounds(window, period):
    index = ("train", "val", "test").index(period)
    return WINDOWS[window][index:index + 2]


"""
ppo_prices:
The price table to give the PPO env for one period of one window.

    window == "original" -> the matching split CSV as is (its own look-back rows included),
                            so results match the archived (saved) runs exactly
    any other window     -> the TRAIN CSV, cut at the end of the period
                            (so these windows must sit inside the train CSV's dates)

The env itself picks the start/end dates (from bounds), so extra earlier rows only act as history.
"""
def ppo_prices(window, period):
    # Preserve the rollout's archived warm-up depth on the original split.
    if window == "original":
        return read_prices(period)
    panel = read_prices("train")
    return panel.loc[panel.index < bounds(window, period)[1]]   # keep everything before the period's end date


# ------------------------------------------------------------------ 4. math helpers


def cross_section(values):
    # try clip like the final exam PPO
    return np.clip((values - values.mean(axis=1, keepdims=True)) /
                   np.maximum(values.std(axis=1, keepdims=True), 1e-9), -3, 3)


"""
momentum_features:
Momentum = assets that went up recently tend to keep going up (for a while).
For 3 lookbacks: 63, 126, 252 trading days (~3, 6, 12 months):
    log price today - log price k days ago = log return over k days
then cross_section -> how each asset ranks against the others.

Output shape = (days, 7 assets, 3 lookbacks)
"""
def momentum_features(log_prices):
    return np.stack([cross_section(log_prices.diff(days).to_numpy()) for days in (63, 126, 252)], axis=2)



def softmax(scores):
    # Turn any scores into weights that are positive and sum to 1 (same idea as _action_to_weights in base_env.py).
    # subtracting the max first does not change the result, it only stops np.exp from overflowing.
    # 2works row by row (along the last axis), so it can do many days at once.
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)
