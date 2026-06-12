import os
import time

import ccxt
import pandas as pd

from src.config import (
    SYMBOL,
    BTC_SYMBOL,
    ETH_SYMBOL,
    TIMEFRAME,
    START_DATE,
    LIMIT_PER_REQUEST,
    MAX_CANDLES,
    RAW_DATA_PATH,
)


def fetch_ohlcv(symbol: str, timeframe: str) -> pd.DataFrame:
    """
    Download OHLCV historical data from Binance from START_DATE until the latest available candle.
    """

    exchange = ccxt.binance({
        "enableRateLimit": True,
    })

    all_candles = []

    since = exchange.parse8601(START_DATE)
    previous_last_timestamp = None

    while True:
        candles = exchange.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            since=since,
            limit=LIMIT_PER_REQUEST,
        )

        if not candles:
            break

        last_timestamp = candles[-1][0]

        if previous_last_timestamp == last_timestamp:
            break

        all_candles.extend(candles)

        previous_last_timestamp = last_timestamp
        since = last_timestamp + 1

        print(f"{symbol}: downloaded {len(all_candles)} candles")

        time.sleep(exchange.rateLimit / 1000)

        if len(candles) < LIMIT_PER_REQUEST:
            break

        if len(all_candles) >= MAX_CANDLES:
            print(f"{symbol}: reached safety limit MAX_CANDLES={MAX_CANDLES}")
            break

    df = pd.DataFrame(
        all_candles,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )

    if df.empty:
        raise ValueError(f"No data was downloaded for symbol: {symbol}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.sort_values("timestamp")
    df = df.reset_index(drop=True)

    return df


def save_raw_data() -> None:
    """
    Download TRB, BTC, and ETH data and save them into data/raw.
    """

    os.makedirs(RAW_DATA_PATH, exist_ok=True)

    symbols = {
        "trb": SYMBOL,
        "btc": BTC_SYMBOL,
        "eth": ETH_SYMBOL,
    }

    for name, symbol in symbols.items():
        print(f"\nDownloading data for {symbol} ...")

        df = fetch_ohlcv(
            symbol=symbol,
            timeframe=TIMEFRAME,
        )

        file_path = f"{RAW_DATA_PATH}/{name}_{TIMEFRAME}.csv"
        df.to_csv(file_path, index=False)

        print(f"Saved file: {file_path}")
        print(f"From: {df['timestamp'].min()}")
        print(f"To: {df['timestamp'].max()}")
        print(f"Final candles count: {len(df)}")


if __name__ == "__main__":
    save_raw_data()