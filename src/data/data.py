import hashlib
import json

from .preprocessing import prepare_env_prices
from .data_check import validate_prices, summarize_coverage
from .split import create_split
from . import config


def export_liz_prices(prices):
    protocol_path = config.PROJECT_ROOT / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    dates = protocol["windows"]["original"]
    prices = prices.loc[:, protocol["tickers"]]

    # Use a common snapshot for all three splits so their warm-up rows agree.
    snapshots = {
        f"{name}.csv": create_split(prices, start, end, window=60)
        for name, start, end in zip(("train", "val", "test"), dates, dates[1:])
    }
    data_dir = config.PROJECT_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    hashes = {}
    for name, frame in snapshots.items():
        path = data_dir / name
        frame.to_csv(path, index_label="Date")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if hashes != protocol["data_sha256"]:
        protocol["data_sha256"] = hashes
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Liz price snapshots to {data_dir}")


def main():
    from .download import download_raw_data

    raw_data, _ = download_raw_data(config.TICKERS, config.START, config.END)
    env_prices = prepare_env_prices(raw_data, config.TICKERS)
    validate_prices(env_prices, config.TICKERS)

    print("Coverage Summary:")
    print(summarize_coverage(env_prices))

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    env_prices.to_csv(config.PROCESSED_DATA_DIR / "env_prices.csv")
    export_liz_prices(env_prices)


if __name__ == "__main__":
    main()
