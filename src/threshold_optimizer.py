import os

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    TAKE_PROFIT_PCT,
    STOP_LOSS_PCT,
)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


def evaluate_threshold(df: pd.DataFrame, threshold: float) -> dict:
    trades = df[df["probability"] >= threshold].copy()

    if trades.empty:
        return {
            "threshold": threshold,
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "expectancy": 0,
            "max_drawdown": 0,
            "final_return": 0,
        }

    trades["result"] = trades["label"].apply(lambda x: "win" if int(x) == 1 else "loss")
    trades["pnl_pct"] = trades["label"].apply(
        lambda x: TAKE_PROFIT_PCT if int(x) == 1 else -STOP_LOSS_PCT
    )

    trades["equity"] = (1 + trades["pnl_pct"]).cumprod()
    trades["cum_pnl_pct"] = trades["equity"] - 1

    wins = trades[trades["result"] == "win"]
    losses = trades[trades["result"] == "loss"]

    total_trades = len(trades)
    win_count = len(wins)
    loss_count = len(losses)

    win_rate = win_count / total_trades if total_trades > 0 else 0

    gross_profit = wins["pnl_pct"].sum() if win_count > 0 else 0
    gross_loss = abs(losses["pnl_pct"].sum()) if loss_count > 0 else 0

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    avg_win = wins["pnl_pct"].mean() if win_count > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if loss_count > 0 else 0
    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

    max_drawdown = calculate_max_drawdown(trades["equity"])
    final_return = trades["cum_pnl_pct"].iloc[-1]

    return {
        "threshold": threshold,
        "trades": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "max_drawdown": max_drawdown,
        "final_return": final_return,
    }


def optimize_thresholds():
    predictions_path = f"{PROCESSED_DATA_PATH}/test_predictions.csv"

    df = pd.read_csv(predictions_path)

    min_probability = df["probability"].min()
    max_probability = df["probability"].max()

    print("\n========== Probability Range ==========")
    print(f"Min probability: {min_probability:.6f}")
    print(f"Max probability: {max_probability:.6f}")
    print("=======================================")

    thresholds = np.arange(
        max(0.30, min_probability),
        min(0.90, max_probability) + 0.001,
        0.001,
    )

    results = []

    for threshold in thresholds:
        result = evaluate_threshold(df, threshold)
        results.append(result)

    results_df = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)

    output_path = "reports/threshold_optimization.csv"
    results_df.to_csv(output_path, index=False)

    filtered = results_df[results_df["trades"] >= 20].copy()

    if filtered.empty:
        print("\nNo threshold produced at least 20 trades.")
        print(f"Saved full results to: {output_path}")
        return results_df

    filtered = filtered.sort_values(
        by=["profit_factor", "final_return", "trades"],
        ascending=[False, False, False],
    )

    print("\n========== Top Thresholds ==========")
    print(
        filtered[
            [
                "threshold",
                "trades",
                "win_rate",
                "profit_factor",
                "expectancy",
                "max_drawdown",
                "final_return",
            ]
        ].head(15)
    )
    print("====================================")

    best = filtered.iloc[0]

    print("\n========== Best Threshold ==========")
    print(f"Threshold: {best['threshold']:.3f}")
    print(f"Trades: {int(best['trades'])}")
    print(f"Win Rate: {best['win_rate']:.2%}")
    print(f"Profit Factor: {best['profit_factor']:.3f}")
    print(f"Expectancy: {best['expectancy']:.4%}")
    print(f"Max Drawdown: {best['max_drawdown']:.2%}")
    print(f"Final Return: {best['final_return']:.2%}")
    print("====================================")

    print(f"\nSaved threshold results to: {output_path}")

    return results_df


if __name__ == "__main__":
    optimize_thresholds()