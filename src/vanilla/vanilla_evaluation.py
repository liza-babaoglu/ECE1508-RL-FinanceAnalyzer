import numpy as np
import pandas as pd


def run_model_record(env, model=None):
    observation, _ = env.reset(seed=0)
    rows = []


    # Iterate, every interation is one decision step and one day trading
    while True:

        # buy and hold case
        if model is None:
            result = env._step_weights(env.current_weights.copy())

        # model case(Ex: DQN, SAC)
        else:
            action, _ = model.predict(observation, deterministic=True)
            result = env.step(action)

        observation, _, terminated, truncated, info = result
        rows.append({
            "date": info["date"],
            "nav": info["portfolio_value"],
            "net_return": info["net_return"],
            "turnover": info["turnover_ratio"],
            "transaction_cost": info["transaction_cost"],
        })
        if terminated or truncated:
            return pd.DataFrame(rows)


def annualized_sharpe(daily_returns):

    if len(daily_returns) < 2:
        return None
    
    volatility = daily_returns.std(ddof=1)
    if volatility == 0.0:
        return None

    sharpe = float(np.sqrt(252) * daily_returns.mean() / volatility)
    return sharpe


def evaluate(model, env, benchmark_env):

    # Run the model and benchmark
    daily_model_result = run_model_record(env, model)
    benchmark_result = run_model_record(benchmark_env)

    # NOTE: Some concatation data works, not important, just to compare model and benchmark case
    daily = daily_model_result.merge(
        benchmark_result[["date", "nav", "net_return"]].rename(
            columns={"nav": "benchmark_nav", "net_return": "benchmark_net_return"}
        ),
        on="date",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not daily["_merge"].eq("both").all():
        raise ValueError("Model and benchmark must settle on the same dates.")
    daily = daily.drop(columns="_merge")

    # NOTE: Calculate the total return and the benchmark return, don't change unless you know what u doing

    # Construct a array of the net asset value of oirtfolio
    nav = np.r_[1.0, daily["nav"].to_numpy()]
    # Calculate the drawdown from the previous highest value
    drawdowns = 1.0 - nav / np.maximum.accumulate(nav)
    daily["drawdown"] = drawdowns[1:]
    # Calculate the return
    total_return = float(nav[-1] - 1.0)
    benchmark_return = float(daily["benchmark_nav"].iloc[-1] - 1.0)

    
    return {
        "final_value": float(nav[-1]),
        "fee_bps": env.transaction_cost_rate * 10_000,
        "total_return": total_return,
        "sharpe": annualized_sharpe(daily["net_return"]),
        "max_drawdown": float(drawdowns.max()),
        "daily_turnover": float(daily["turnover"].mean()),
        "fees": float(daily["transaction_cost"].sum()),
        "benchmark": benchmark_return,
        "benchmark_sharpe": annualized_sharpe(daily["benchmark_net_return"]),
        "win": total_return > benchmark_return,
    }, daily
