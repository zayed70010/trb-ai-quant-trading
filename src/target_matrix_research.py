import os

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)
from src.labeling import create_trade_label


# ==============================
# Target / Stop / Horizon Matrix
# ==============================

TP_LIST = [0.01]  # هدفك الحالي: +1%

SL_LIST = [
    0.005,   # 0.5%
    0.007,   # 0.7%
    0.010,   # 1.0%
    0.013,   # 1.3%
    0.015,   # 1.5%
]

HORIZON_LIST = [
    12,
    24,
    48,
    72,
]

REPORT_PATH = "reports/target_matrix_report.csv"


def calculate_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def apply_no_overlap(df: pd.DataFrame) -> pd.DataFrame:
    """
    كأننا نقول:
    إذا دخلنا صفقة، لا ندخل صفقة ثانية إلا بعد خروج الصفقة الأولى.
    """

    selected_indexes = []
    next_allowed_bar = -1

    for idx, row in df.iterrows():
        current_bar = int(row["bar_index"])

        if current_bar <= next_allowed_bar:
            continue

        selected_indexes.append(idx)
        next_allowed_bar = int(row["label_exit_index"])

    return df.loc[selected_indexes].copy()


def evaluate_target_setup(
    features_df: pd.DataFrame,
    tp_pct: float,
    sl_pct: float,
    horizon: int,
) -> dict:
    labeled = create_trade_label(
        df=features_df.copy(),
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        horizon=horizon,
    )

    labeled = labeled.sort_values("timestamp").reset_index(drop=True)
    labeled["bar_index"] = labeled["entry_bar_index"].astype(int)
    labeled["label_exit_index"] = labeled["label_exit_index"].astype(int)
    labeled["exit_bars"] = labeled["label_exit_index"] - labeled["bar_index"]

    trades = apply_no_overlap(labeled)

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    net_win = tp_pct - round_trip_cost
    net_loss = sl_pct + round_trip_cost

    breakeven_win_rate = net_loss / (net_win + net_loss)

    trades["pnl_pct"] = np.where(
        trades["label"] == 1,
        net_win,
        -net_loss,
    )

    trades["equity"] = (1 + trades["pnl_pct"]).cumprod()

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
    final_return = trades["equity"].iloc[-1] - 1 if total_trades > 0 else 0.0
    max_drawdown = calculate_max_drawdown(trades["equity"])
    avg_exit_bars = trades["exit_bars"].mean() if total_trades > 0 else 0.0

    label_1_count = int((labeled["label"] == 1).sum())
    label_0_count = int((labeled["label"] == 0).sum())
    label_win_rate_all_rows = label_1_count / len(labeled) if len(labeled) > 0 else 0.0

    score = 0.0
    score += profit_factor * 3.0
    score += expectancy * 200.0
    score += final_return * 1.0
    score -= abs(max_drawdown) * 2.0

    if win_rate < breakeven_win_rate:
        score -= 2.0

    return {
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "horizon": horizon,
        "trades_no_overlap": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "breakeven_win_rate": breakeven_win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "final_return": final_return,
        "max_drawdown": max_drawdown,
        "avg_exit_bars": avg_exit_bars,
        "all_rows_win_rate": label_win_rate_all_rows,
        "all_rows_wins": label_1_count,
        "all_rows_losses": label_0_count,
        "net_win_pct": net_win,
        "net_loss_pct": -net_loss,
        "score": score,
    }


def run_target_matrix_research() -> None:
    os.makedirs("reports", exist_ok=True)

    features_path = f"{PROCESSED_DATA_PATH}/features.csv"

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"لم أجد الملف: {features_path}\n"
            "شغّل أولًا: python -m src.feature_engineering"
        )

    features_df = pd.read_csv(features_path, parse_dates=["timestamp"])
    features_df = features_df.sort_values("timestamp").reset_index(drop=True)

    rows = []

    print("\n========== Target Matrix Research ==========")
    print(f"Rows: {len(features_df)}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.2%}")
    print("No-overlap mode: ON")
    print("============================================\n")

    for tp_pct in TP_LIST:
        for sl_pct in SL_LIST:
            for horizon in HORIZON_LIST:
                result = evaluate_target_setup(
                    features_df=features_df,
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    horizon=horizon,
                )
                rows.append(result)

                print(
                    f"TP={tp_pct:.2%} | "
                    f"SL={sl_pct:.2%} | "
                    f"H={horizon:<2} | "
                    f"Trades={result['trades_no_overlap']:<5} | "
                    f"WR={result['win_rate']:.2%} | "
                    f"BE={result['breakeven_win_rate']:.2%} | "
                    f"PF={result['profit_factor']:.3f} | "
                    f"Return={result['final_return']:.2%} | "
                    f"DD={result['max_drawdown']:.2%}"
                )

    report = pd.DataFrame(rows)
    report = report.sort_values(
        ["score", "profit_factor", "expectancy"],
        ascending=False,
    )

    report.to_csv(REPORT_PATH, index=False)

    print("\n========== Top Results ==========")

    show_cols = [
        "tp_pct",
        "sl_pct",
        "horizon",
        "trades_no_overlap",
        "win_rate",
        "breakeven_win_rate",
        "profit_factor",
        "expectancy",
        "final_return",
        "max_drawdown",
        "avg_exit_bars",
        "score",
    ]

    display_df = report[show_cols].head(20).copy()

    for col in [
        "tp_pct",
        "sl_pct",
        "win_rate",
        "breakeven_win_rate",
        "expectancy",
        "final_return",
        "max_drawdown",
    ]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.2%}")

    display_df["profit_factor"] = display_df["profit_factor"].map(lambda x: f"{x:.3f}")
    display_df["avg_exit_bars"] = display_df["avg_exit_bars"].map(lambda x: f"{x:.2f}")
    display_df["score"] = display_df["score"].map(lambda x: f"{x:.3f}")

    print(display_df.to_string(index=False))

    print("\nSaved report:")
    print(REPORT_PATH)


if __name__ == "__main__":
    run_target_matrix_research()