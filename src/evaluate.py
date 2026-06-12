import numpy as np
import pandas as pd

from src.config import TRADES_REPORT_PATH


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """
    حساب أكبر هبوط من القمة.
    """
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


def calculate_streaks(results):
    """
    حساب أكبر سلسلة أرباح وأكبر سلسلة خسائر.
    """

    max_win_streak = 0
    max_loss_streak = 0

    current_win = 0
    current_loss = 0

    for result in results:
        if result == "win":
            current_win += 1
            current_loss = 0
        else:
            current_loss += 1
            current_win = 0

        max_win_streak = max(max_win_streak, current_win)
        max_loss_streak = max(max_loss_streak, current_loss)

    return max_win_streak, max_loss_streak


def evaluate_trades():
    """
    تقييم نتائج الصفقات المحفوظة في reports/backtest_trades.csv
    """

    try:
        trades_df = pd.read_csv(TRADES_REPORT_PATH)
    except pd.errors.EmptyDataError:
        print("ملف الصفقات فارغ، لا توجد صفقات للتقييم.")
        return
    except FileNotFoundError:
        print("ملف الصفقات غير موجود. شغّل backtest أولًا.")
        return

    if trades_df.empty:
        print("لا توجد صفقات للتقييم حسب Threshold الحالي.")
        return
    total_trades = len(trades_df)

    wins = trades_df[trades_df["result"] == "win"]
    losses = trades_df[trades_df["result"] == "loss"]

    win_count = len(wins)
    loss_count = len(losses)

    win_rate = win_count / total_trades if total_trades > 0 else 0

    avg_win = wins["pnl_pct"].mean() if win_count > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if loss_count > 0 else 0

    gross_profit = wins["pnl_pct"].sum() if win_count > 0 else 0
    gross_loss = abs(losses["pnl_pct"].sum()) if loss_count > 0 else 0

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

    max_drawdown = calculate_max_drawdown(trades_df["equity"])

    max_win_streak, max_loss_streak = calculate_streaks(
        trades_df["result"].tolist()
    )

    returns = trades_df["pnl_pct"]

    sharpe = 0
    if returns.std() != 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(len(returns))

    last_50 = trades_df.tail(50)
    last_200 = trades_df.tail(200)

    last_50_win_rate = (
        (last_50["result"] == "win").mean() if len(last_50) > 0 else 0
    )

    last_200_win_rate = (
        (last_200["result"] == "win").mean() if len(last_200) > 0 else 0
    )

    print("\n========== Backtest Evaluation ==========")
    print(f"Total Trades: {total_trades}")
    print(f"Wins: {win_count}")
    print(f"Losses: {loss_count}")
    print(f"Win Rate: {win_rate:.2%}")
    print(f"Average Win: {avg_win:.2%}")
    print(f"Average Loss: {avg_loss:.2%}")
    print(f"Profit Factor: {profit_factor:.3f}")
    print(f"Expectancy: {expectancy:.4%}")
    print(f"Max Drawdown: {max_drawdown:.2%}")
    print(f"Sharpe Ratio Approx: {sharpe:.3f}")
    print(f"Max Win Streak: {max_win_streak}")
    print(f"Max Loss Streak: {max_loss_streak}")
    print(f"Last 50 Win Rate: {last_50_win_rate:.2%}")
    print(f"Last 200 Win Rate: {last_200_win_rate:.2%}")
    print(f"Final Return: {trades_df['cum_pnl_pct'].iloc[-1]:.2%}")
    print("=========================================")


if __name__ == "__main__":
    evaluate_trades()