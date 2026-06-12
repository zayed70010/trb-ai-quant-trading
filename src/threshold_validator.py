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


def find_best_threshold_on_validation(validation_df: pd.DataFrame) -> pd.Series:
    min_probability = validation_df["probability"].min()
    max_probability = validation_df["probability"].max()

    print("\n========== Validation Probability Range ==========")
    print(f"Min probability: {min_probability:.6f}")
    print(f"Max probability: {max_probability:.6f}")
    print("==================================================")

    thresholds = np.arange(
        max(0.30, min_probability),
        min(0.90, max_probability) + 0.001,
        0.001,
    )

    results = []

    for threshold in thresholds:
        result = evaluate_threshold(validation_df, threshold)
        results.append(result)

    results_df = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)

    validation_output_path = "reports/validation_thresholds.csv"
    results_df.to_csv(validation_output_path, index=False)

    filtered = results_df[results_df["trades"] >= 50].copy()

    if filtered.empty:
        print("No validation threshold produced at least 50 trades.")
        filtered = results_df[results_df["trades"] > 0].copy()

    filtered = filtered.sort_values(
        by=["profit_factor", "final_return", "trades"],
        ascending=[False, False, False],
    )

    print("\n========== Top Validation Thresholds ==========")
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
    print("===============================================")

    best = filtered.iloc[0]

    print("\n========== Selected Threshold From Validation ==========")
    print(f"Threshold: {best['threshold']:.3f}")
    print(f"Trades: {int(best['trades'])}")
    print(f"Win Rate: {best['win_rate']:.2%}")
    print(f"Profit Factor: {best['profit_factor']:.3f}")
    print(f"Expectancy: {best['expectancy']:.4%}")
    print(f"Max Drawdown: {best['max_drawdown']:.2%}")
    print(f"Final Return: {best['final_return']:.2%}")
    print("========================================================")

    return best


def validate_threshold_on_test():
    validation_path = f"{PROCESSED_DATA_PATH}/validation_predictions.csv"
    test_path = f"{PROCESSED_DATA_PATH}/test_predictions.csv"

    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    best = find_best_threshold_on_validation(validation_df)
    selected_threshold = float(best["threshold"])

    test_result = evaluate_threshold(test_df, selected_threshold)

    print("\n========== Test Result Using Validation Threshold ==========")
    print(f"Threshold: {test_result['threshold']:.3f}")
    print(f"Trades: {int(test_result['trades'])}")
    print(f"Wins: {int(test_result['wins'])}")
    print(f"Losses: {int(test_result['losses'])}")
    print(f"Win Rate: {test_result['win_rate']:.2%}")
    print(f"Profit Factor: {test_result['profit_factor']:.3f}")
    print(f"Expectancy: {test_result['expectancy']:.4%}")
    print(f"Max Drawdown: {test_result['max_drawdown']:.2%}")
    print(f"Final Return: {test_result['final_return']:.2%}")
    print("============================================================")

    output_path = "reports/test_result_with_validation_threshold.csv"
    pd.DataFrame([test_result]).to_csv(output_path, index=False)

    print(f"\nSaved test validation result to: {output_path}")

    return test_result


if __name__ == "__main__":
    validate_threshold_on_test()