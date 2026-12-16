# ECE1508 RL Dynamic Portfolio Management

This project compares standalone PPO, SAC, and DQN with a four-sleeve portfolio
that combines a static allocation, momentum, drawdown, and PPO. The original
split uses 2008–2018 for training, 2019–2020 for validation, and 2021–2025 for testing.

## Environment setup

Use Python 3.12.

**Windows**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

**macOS or Linux**

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Our example checkpoints were produced with Python 3.12.7, NumPy 1.26.4,
Stable-Baselines3 2.9.2, Gymnasium 1.4.0, and PyTorch 2.15.0.

## Price data

The branch includes the data needed for training and the saved checkpoint for the replay.

| Inputs | Paths |
| --- | --- |
| Standalone PPO, SAC, and DQN | `data/processed/train_prices.csv`, `val_prices.csv`, and `test_prices.csv` in the same directory |
| Four-sleeve PPO | `data/train.csv`, `data/val.csv`, and `data/test.csv` |

### Download a fresh snapshot

You can skip this step to reproduce the bundled results. The downloader fetches
adjusted prices for the seven configured assets from Yahoo Finance. It
rewrites the raw files, `data/processed/env_prices.csv`, and the four-sleeve
splits, and updates their checksums in `protocol.json` when they change.

However, use a separate checkout for a fresh snapshot if you want to keep the
packaged data and results available for replay.

~~~sh
python -B -m src.data.data
~~~

The following command rebuilds the three vanilla splits from the refreshed price panel.

~~~sh
python -B -c "
import pandas as pd
from src.data import config
from src.data.split import create_split

folder = config.PROCESSED_DATA_DIR
prices = pd.read_csv(folder / 'env_prices.csv', index_col=0, parse_dates=True, float_precision='round_trip')
splits = {'train': config.TRAIN_SPLIT, 'val': config.VAL_SPLIT, 'test': config.TEST_SPLIT}
for name, (start, end) in splits.items():
    create_split(prices, start, end, window=30).to_csv(folder / f'{name}_prices.csv', index_label='Date')
"
~~~

## Train and test standalone PPO, SAC, and DQN

Run each algorithm independently with its own command.

~~~sh
python -B -m src.vanilla.vanilla_ppo_dqn_sac_train --algo ppo
python -B -m src.vanilla.vanilla_ppo_dqn_sac_train --algo sac
python -B -m src.vanilla.vanilla_ppo_dqn_sac_train --algo dqn
~~~

Each run uses seed 42 and targets 100,000 training steps. It selects the
checkpoint with the highest validation return, with step zero eligible, then
evaluates it on train, validation, and test. Results print in the terminal and
are saved in `runs/<algo>/<timestamp>/` with the selected model
(`<algo>_best.zip`), metrics, daily results, and checkpoint history.

## Train and test one four-sleeve configuration

This example trains one PPO policy at 10 bps on the original split with seed
42, fits momentum for that fee and window, builds the manifest, and backtests
the selected checkpoint. The example uses `retrained/single/` for its outputs.

~~~sh
python -B -m src.four_strategy.four_strategy_ppo_train --case original --window original --seed 42 --output retrained/single/checkpoints
python -B -m src.four_strategy.fit_momentum --case original --window original --output retrained/single/refit_momentum.json
python -B -m src.four_strategy.build_four_strategy_manifest --runs retrained/single/checkpoints --momentum retrained/single/refit_momentum.json --output retrained/single/manifest.json
python -B -m src.four_strategy.four_strategy_backtest --manifest retrained/single/manifest.json --no-check --case original --window original --seed 42 --workers 1 --output reproduced/single
~~~

The backtest writes two rows to `reproduced/single/metrics.csv`, one for
validation and one for test. Use a new training output path if repeating the
same fee, window, and seed.

| Fee case | Total cost |
| --- | ---: |
| `original` | 10.0 bps |
| `commission_slippage` | 2.9 bps |
| `slippage` | 1.2 bps |
| `free` | 0.0 bps |

The available windows are `2013_2014`, `2015_2016`, `2017_2018`, and
`original` (2021–2025 test). Seeds range from 42 to 49.

## Run the full four-sleeve sweep

~~~sh
python -B -m src.four_strategy.four_strategy_report --workers 4 --format both
~~~

The sweep covers **4 fee settings × 4 windows × 8 seeds = 128 runs**. It fits
momentum, builds the manifest, backtests all selected checkpoints, and reports
the fee-by-window summary. `--format both` prints the summary and saves it as
a CSV. Use `terminal` or `csv` for a single summary format.

The command reuses completed checkpoint grids when the protocol fingerprint
matches. Since the branch ships with a completed sweep, the default command
can reuse the bundled checkpoints and regenerate the reports. To train all
128 models from scratch, move the existing `runs/four_strategy/` directory to
an unused backup path first. The command creates a new output directory at the
original path.

| Output under `runs/four_strategy/` | Contents |
| --- | --- |
| `checkpoints/` | 17 checkpoint ZIPs per run, plus scalers, selections, and validation histories |
| `refit_momentum.json` and `manifest.json` | Fitted momentum coefficients and selected model paths |
| `metrics.csv` | 256 per-seed rows covering validation and test |
| `four_sleeve_summary.csv` | 16 fee-by-window summaries in CSV or both mode |

## Quick replay with a saved model

### Four-sleeve portfolio

This example replays the packaged 10 bps model for the original split and seed 42.

~~~sh
python -B -m src.four_strategy.four_strategy_backtest --manifest runs/four_strategy/manifest.json --no-check --case original --window original --seed 42 --workers 1 --output reproduced/saved-example
~~~

Open `reproduced/saved-example/metrics.csv` for the validation and test results.
The manifest supplies the PPO checkpoint, scaler, static weights, and momentum
coefficients. `--no-check` skips the optional comparison against an archived
reference CSV. Replay still checks the input and checkpoint fingerprints.
Omit `--case`, `--window`, and `--seed` to replay every listed model.

### Standalone PPO, SAC, and DQN

The following evaluates the packaged models on the 2021–2025 test set and
prints net return and annualized Sharpe.

~~~sh
python -B -c "
import pandas as pd
from stable_baselines3 import PPO, SAC, DQN
from src.data import config
from src.vanilla.vanilla_evaluation import evaluate
from src.vanilla.vanilla_portfolio_env import DiscretePortfolioEnv, PortfolioEnv

saved = (
    ('PPO', PPO, PortfolioEnv, 'runs/ppo/20261212-013711-880925/ppo_best.zip'),
    ('SAC', SAC, PortfolioEnv, 'runs/sac/20261212-014033-097205/sac_best.zip'),
    ('DQN', DQN, DiscretePortfolioEnv, 'runs/dqn/20261212-013907-462369/dqn_best.zip'),
)
prices = pd.read_csv(config.PROCESSED_DATA_DIR / 'test_prices.csv', index_col=0, parse_dates=True)
for name, algorithm, env_class, path in saved:
    model = algorithm.load(path, device='cpu')
    metrics, _ = evaluate(model, env_class(prices, *config.TEST_SPLIT), PortfolioEnv(prices, *config.TEST_SPLIT))
    print(name, 'net return:', format(metrics['total_return'], '+.2%'), 'Sharpe:', format(metrics['sharpe'], '.3f'))
"
~~~

## Demo

Run [demo.py](demo.py) from the repository root.

~~~sh
python -B demo.py
~~~

The demo uses bundled prices and saved checkpoints. It prints validation and
test results for one four-sleeve model and test results for standalone PPO,
SAC, and DQN. The table shows net return, buy-and-hold return, annualized
Sharpe, and maximum drawdown.
