import os
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)
from src.labeling import create_trade_label


TP_PCT = 0.01
SL_PCT = 0.015
HORIZON = 72

SUMMARY_PATH = "reports/rule_summary_report.csv"
MONTHLY_PATH = "reports/rule_monthly_report.csv"
TRADES_PATH = "reports/rule_trades_detailed.csv"


def calculate_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def apply_no_overlap(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    mask = mask.reindex(df.index).fillna(False)
    candidates = df[mask].copy()

    selected_indexes = []
    next_allowed_bar = -1

    for idx, row in candidates.iterrows():
        current_bar = int(row["bar_index"])

        if current_bar <= next_allowed_bar:
            continue

        selected_indexes.append(idx)
        next_allowed_bar = int(row["label_exit_index"])

    return df.loc[selected_indexes].copy()


def load_labeled_data() -> pd.DataFrame:
    features_path = f"{PROCESSED_DATA_PATH}/features.csv"

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"لم أجد الملف: {features_path}\n"
            "شغّل أولًا: python -m src.feature_engineering"
        )

    df = pd.read_csv(features_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    labeled = create_trade_label(
        df=df.copy(),
        tp_pct=TP_PCT,
        sl_pct=SL_PCT,
        horizon=HORIZON,
    )

    labeled = labeled.sort_values("timestamp").reset_index(drop=True)
    labeled["bar_index"] = labeled["entry_bar_index"].astype(int)
    labeled["label_exit_index"] = labeled["label_exit_index"].astype(int)
    labeled["exit_bars"] = labeled["label_exit_index"] - labeled["bar_index"]

    return labeled


def get_rule_masks(df: pd.DataFrame) -> dict:
    base_macd = df["macd"] > df["macd_signal"]
    base_sweep = df["liquidity_sweep_low_20"] == 1

    return {
        "strict_macd_sweep_mfi_bb": (
            base_macd
            & base_sweep
            & (df["mfi_14"] < 40)
            & (df["bb_position"] < 0.35)
        ),
        "balanced_macd_sweep_mfi": (
            base_macd
            & base_sweep
            & (df["mfi_14"] < 40)
        ),
        "volume_safe_macd_sweep_bb": (
            base_macd
            & base_sweep
            & (df["bb_position"] < 0.35)
            & (df["volume_zscore_50"] <= 1.0)
        ),
    }


def evaluate_rule(df: pd.DataFrame, rule_name: str, mask: pd.Series) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    trades = apply_no_overlap(df, mask).copy()

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    net_win = TP_PCT - round_trip_cost
    net_loss = SL_PCT + round_trip_cost
    breakeven_win_rate = net_loss / (net_win + net_loss)

    trades["rule_name"] = rule_name
    trades["pnl_pct"] = np.where(trades["label"] == 1, net_win, -net_loss)
    trades["result"] = np.where(trades["label"] == 1, "win", "loss")
    trades["equity"] = (1 + trades["pnl_pct"]).cumprod()
    trades["cum_return"] = trades["equity"] - 1
    trades["year"] = trades["timestamp"].dt.year
    trades["month"] = trades["timestamp"].dt.to_period("M").astype(str)

    wins = trades[trades["label"] == 1]
    losses = trades[trades["label"] == 0]

    total_trades = len(trades)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = win_count / total_trades if total_trades > 0 else 0.0

    gross_profit = wins["pnl_pct"].sum() if win_count > 0 else 0.0
    gross_loss = abs(losses["pnl_pct"].sum()) if loss_count > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 99.0

    expectancy = trades["pnl_pct"].mean() if total_trades > 0 else 0.0
    final_return = trades["cum_return"].iloc[-1] if total_trades > 0 else 0.0
    max_drawdown = calculate_max_drawdown(trades["equity"])
    avg_exit_bars = trades["exit_bars"].mean() if total_trades > 0 else 0.0

    summary = {
        "rule_name": rule_name,
        "tp_pct": TP_PCT,
        "sl_pct": SL_PCT,
        "horizon": HORIZON,
        "trades": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "breakeven_win_rate": breakeven_win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "final_return": final_return,
        "max_drawdown": max_drawdown,
        "avg_exit_bars": avg_exit_bars,
        "first_trade": trades["timestamp"].min() if total_trades > 0 else None,
        "last_trade": trades["timestamp"].max() if total_trades > 0 else None,
    }

    monthly = (
        trades.groupby("month")
        .agg(
            trades=("label", "count"),
            wins=("label", "sum"),
            pnl_pct=("pnl_pct", "sum"),
            avg_exit_bars=("exit_bars", "mean"),
        )
        .reset_index()
    )

    monthly["rule_name"] = rule_name
    monthly["losses"] = monthly["trades"] - monthly["wins"]
    monthly["win_rate"] = monthly["wins"] / monthly["trades"]

    return summary, monthly, trades


def run_rule_time_report() -> None:
    os.makedirs("reports", exist_ok=True)

    print("\n========== Rule Time Report ==========")
    print(f"TP: {TP_PCT:.2%}")
    print(f"SL: {SL_PCT:.2%}")
    print(f"Horizon: {HORIZON}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.2%}")
    print("======================================\n")

    df = load_labeled_data()
    rule_masks = get_rule_masks(df)

    summary_rows = []
    monthly_rows = []
    trade_rows = []

    for rule_name, mask in rule_masks.items():
        summary, monthly, trades = evaluate_rule(df, rule_name, mask)

        summary_rows.append(summary)
        monthly_rows.append(monthly)
        trade_rows.append(trades)

    summary_df = pd.DataFrame(summary_rows)
    monthly_df = pd.concat(monthly_rows, ignore_index=True)
    trades_df = pd.concat(trade_rows, ignore_index=True)

    summary_df = summary_df.sort_values(
        ["profit_factor", "win_rate", "final_return"],
        ascending=False,
    )

    monthly_df = monthly_df.sort_values(["rule_name", "month"])
    trades_df = trades_df.sort_values(["rule_name", "timestamp"])

    summary_df.to_csv(SUMMARY_PATH, index=False)
    monthly_df.to_csv(MONTHLY_PATH, index=False)
    trades_df.to_csv(TRADES_PATH, index=False)

    print("========== Summary ==========")

    display_summary = summary_df.copy()

    for col in [
        "tp_pct",
        "sl_pct",
        "win_rate",
        "breakeven_win_rate",
        "expectancy",
        "final_return",
        "max_drawdown",
    ]:
        display_summary[col] = display_summary[col].map(lambda x: f"{x:.2%}")

    display_summary["profit_factor"] = display_summary["profit_factor"].map(lambda x: f"{x:.3f}")
    display_summary["avg_exit_bars"] = display_summary["avg_exit_bars"].map(lambda x: f"{x:.2f}")

    print(display_summary.to_string(index=False))

    print("\n========== Monthly ==========")

    display_monthly = monthly_df.copy()
    display_monthly["win_rate"] = display_monthly["win_rate"].map(lambda x: f"{x:.2%}")
    display_monthly["pnl_pct"] = display_monthly["pnl_pct"].map(lambda x: f"{x:.2%}")
    display_monthly["avg_exit_bars"] = display_monthly["avg_exit_bars"].map(lambda x: f"{x:.2f}")

    print(display_monthly.to_string(index=False))

    print("\nSaved reports:")
    print(SUMMARY_PATH)
    print(MONTHLY_PATH)
    print(TRADES_PATH)


if __name__ == "__main__":
    run_rule_time_report()