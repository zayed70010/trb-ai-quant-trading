import os

import pandas as pd
import matplotlib.pyplot as plt

from src.config import TRADES_REPORT_PATH


def load_trades() -> pd.DataFrame:
    trades = pd.read_csv(TRADES_REPORT_PATH, parse_dates=["timestamp"])

    if trades.empty:
        raise ValueError("No trades found. Run backtest first.")

    trades = trades.sort_values("timestamp").reset_index(drop=True)

    if "equity" not in trades.columns:
        trades["equity"] = (1 + trades["pnl_pct"]).cumprod()

    if "cum_pnl_pct" not in trades.columns:
        trades["cum_pnl_pct"] = trades["equity"] - 1

    trades["year"] = trades["timestamp"].dt.year
    trades["month"] = trades["timestamp"].dt.to_period("M").astype(str)

    return trades


def calculate_summary(trades: pd.DataFrame) -> None:
    total_trades = len(trades)
    wins = trades[trades["result"] == "win"]
    losses = trades[trades["result"] == "loss"]

    win_rate = len(wins) / total_trades if total_trades > 0 else 0

    gross_profit = wins["pnl_pct"].sum()
    gross_loss = abs(losses["pnl_pct"].sum())

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    avg_win = wins["pnl_pct"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if len(losses) > 0 else 0

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

    final_return = trades["cum_pnl_pct"].iloc[-1]

    running_max = trades["equity"].cummax()
    drawdown = (trades["equity"] - running_max) / running_max
    max_drawdown = drawdown.min()

    print("\n========== Trade Summary ==========")
    print(f"Total Trades: {total_trades}")
    print(f"Wins: {len(wins)}")
    print(f"Losses: {len(losses)}")
    print(f"Win Rate: {win_rate:.2%}")
    print(f"Average Win: {avg_win:.2%}")
    print(f"Average Loss: {avg_loss:.2%}")
    print(f"Profit Factor: {profit_factor:.3f}")
    print(f"Expectancy: {expectancy:.4%}")
    print(f"Max Drawdown: {max_drawdown:.2%}")
    print(f"Final Return: {final_return:.2%}")
    print("===================================")


def analyze_recent_trades(trades: pd.DataFrame) -> None:
    print("\n========== Recent Trades ==========")

    for n in [50, 100, 200]:
        recent = trades.tail(n)

        if recent.empty:
            continue

        win_rate = (recent["result"] == "win").mean()
        recent_return = (1 + recent["pnl_pct"]).prod() - 1

        print(f"Last {n} trades:")
        print(f"  Trades: {len(recent)}")
        print(f"  Win Rate: {win_rate:.2%}")
        print(f"  Return: {recent_return:.2%}")

    print("===================================")


def analyze_by_year(trades: pd.DataFrame) -> pd.DataFrame:
    yearly = trades.groupby("year").agg(
        trades=("result", "count"),
        wins=("result", lambda x: (x == "win").sum()),
        losses=("result", lambda x: (x == "loss").sum()),
        total_pnl=("pnl_pct", "sum"),
    ).reset_index()

    yearly["win_rate"] = yearly["wins"] / yearly["trades"]

    print("\n========== Yearly Performance ==========")
    print(yearly)
    print("========================================")

    return yearly


def analyze_by_month(trades: pd.DataFrame) -> pd.DataFrame:
    monthly = trades.groupby("month").agg(
        trades=("result", "count"),
        wins=("result", lambda x: (x == "win").sum()),
        losses=("result", lambda x: (x == "loss").sum()),
        total_pnl=("pnl_pct", "sum"),
    ).reset_index()

    monthly["win_rate"] = monthly["wins"] / monthly["trades"]

    print("\n========== Monthly Performance ==========")
    print(monthly.tail(24))
    print("=========================================")

    return monthly


def plot_equity_curve(trades: pd.DataFrame) -> None:
    os.makedirs("reports", exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.plot(trades["timestamp"], trades["equity"])
    plt.title("Equity Curve")
    plt.xlabel("Time")
    plt.ylabel("Equity")
    plt.grid(True)

    output_path = "reports/equity_curve.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nEquity curve saved to: {output_path}")


def save_analysis_files(
    trades: pd.DataFrame,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
) -> None:
    os.makedirs("reports", exist_ok=True)

    trades.to_csv("reports/analyzed_trades.csv", index=False)
    yearly.to_csv("reports/yearly_performance.csv", index=False)
    monthly.to_csv("reports/monthly_performance.csv", index=False)

    print("\nSaved analysis files:")
    print("reports/analyzed_trades.csv")
    print("reports/yearly_performance.csv")
    print("reports/monthly_performance.csv")


def main():
    trades = load_trades()

    calculate_summary(trades)
    analyze_recent_trades(trades)

    yearly = analyze_by_year(trades)
    monthly = analyze_by_month(trades)

    plot_equity_curve(trades)
    save_analysis_files(trades, yearly, monthly)


if __name__ == "__main__":
    main()