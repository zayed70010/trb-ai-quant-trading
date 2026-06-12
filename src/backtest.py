import os

import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    TRADES_REPORT_PATH,
    TAKE_PROFIT_PCT,
    STOP_LOSS_PCT,
    PROBABILITY_THRESHOLD,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)


TRADE_COLUMNS = [
    "timestamp",
    "symbol",
    "signal",
    "entry",
    "take_profit",
    "stop_loss",
    "probability",
    "result",
    "gross_pnl_pct",
    "cost_pct",
    "pnl_pct",
    "label_exit_reason",
    "equity",
    "cum_pnl_pct",
]


def run_backtest():
    """
    Backtest on test predictions.
    Enters a BUY trade when probability >= threshold.
    Includes fees and slippage.
    """

    df = pd.read_csv(
        f"{PROCESSED_DATA_PATH}/test_predictions.csv",
        parse_dates=["timestamp"],
    )

    trades = []

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    for _, row in df.iterrows():
        probability = row["probability"]

        if probability < PROBABILITY_THRESHOLD:
            continue

        entry_price = row["close"]
        take_profit = entry_price * (1 + TAKE_PROFIT_PCT)
        stop_loss = entry_price * (1 - STOP_LOSS_PCT)

        label = int(row["label"])

        if label == 1:
            result = "win"
            gross_pnl_pct = TAKE_PROFIT_PCT
        else:
            result = "loss"
            gross_pnl_pct = -STOP_LOSS_PCT

        net_pnl_pct = gross_pnl_pct - round_trip_cost

        trades.append({
            "timestamp": row["timestamp"],
            "symbol": "TRB/USDT",
            "signal": "BUY",
            "entry": entry_price,
            "take_profit": take_profit,
            "stop_loss": stop_loss,
            "probability": probability,
            "result": result,
            "gross_pnl_pct": gross_pnl_pct,
            "cost_pct": round_trip_cost,
            "pnl_pct": net_pnl_pct,
            "label_exit_reason": row["label_exit_reason"],
        })

    os.makedirs("reports", exist_ok=True)

    if not trades:
        trades_df = pd.DataFrame(columns=TRADE_COLUMNS)
        trades_df.to_csv(TRADES_REPORT_PATH, index=False)
        print("No trades found with current threshold.")
        print(f"Empty structured file saved to: {TRADES_REPORT_PATH}")
        return trades_df

    trades_df = pd.DataFrame(trades)

    trades_df["equity"] = (1 + trades_df["pnl_pct"]).cumprod()
    trades_df["cum_pnl_pct"] = trades_df["equity"] - 1

    trades_df = trades_df[TRADE_COLUMNS]
    trades_df.to_csv(TRADES_REPORT_PATH, index=False)

    print(f"Trades report saved to: {TRADES_REPORT_PATH}")
    print(f"Round-trip cost applied: {round_trip_cost:.4%}")

    return trades_df


if __name__ == "__main__":
    run_backtest()