import os
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)
from src.labeling import create_trade_label


TP_LIST = [0.008, 0.010, 0.012]
SL_LIST = [0.012, 0.015, 0.018]
HORIZON_LIST = [48, 72, 96]

REPORT_PATH = "reports/rule_robustness_report.csv"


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


def load_features() -> pd.DataFrame:
    features_path = f"{PROCESSED_DATA_PATH}/features.csv"

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"File not found: {features_path}\n"
            "Run first: python -m src.feature_engineering"
        )

    df = pd.read_csv(features_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def build_rule_masks(df: pd.DataFrame) -> dict:
    macd_bullish = df["macd"] > df["macd_signal"]
    sweep_low = df["liquidity_sweep_low_20"] == 1

    return {
        "strict_macd_sweep_mfi_bb": (
            macd_bullish
            & sweep_low
            & (df["mfi_14"] < 40)
            & (df["bb_position"] < 0.35)
        ),
        "balanced_macd_sweep_mfi": (
            macd_bullish
            & sweep_low
            & (df["mfi_14"] < 40)
        ),
        "volume_safe_macd_sweep_bb": (
            macd_bullish
            & sweep_low
            & (df["bb_position"] < 0.35)
            & (df["volume_zscore_50"] <= 1.0)
        ),
    }


def evaluate_rule(
    labeled_df: pd.DataFrame,
    rule_name: str,
    mask: pd.Series,
    tp_pct: float,
    sl_pct: float,
    horizon: int,
) -> dict:
    trades = apply_no_overlap(labeled_df, mask)

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    net_win = tp_pct - round_trip_cost
    net_loss = sl_pct + round_trip_cost

    breakeven_win_rate = net_loss / (net_win + net_loss)

    if len(trades) == 0:
        return {
            "rule_name": rule_name,
            "tp_pct": tp_pct,
            "sl_pct": sl_pct,
            "horizon": horizon,
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "breakeven_win_rate": breakeven_win_rate,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "final_return": 0.0,
            "max_drawdown": 0.0,
            "avg_exit_bars": 0.0,
            "score": -999.0,
        }

    trades = trades.copy()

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

    expectancy = trades["pnl_pct"].mean()
    final_return = trades["equity"].iloc[-1] - 1
    max_drawdown = calculate_max_drawdown(trades["equity"])
    avg_exit_bars = trades["label_exit_index"].sub(trades["bar_index"]).mean()

    score = 0.0
    score += profit_factor * 4.0
    score += win_rate * 4.0
    score += expectancy * 200.0
    score += final_return * 1.5
    score -= abs(max_drawdown) * 3.0

    if total_trades < 20:
        score -= 2.0

    if win_rate < breakeven_win_rate:
        score -= 3.0

    if profit_factor < 1.0:
        score -= 3.0

    return {
        "rule_name": rule_name,
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "horizon": horizon,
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
        "score": score,
    }


def run_rule_robustness_test() -> None:
    os.makedirs("reports", exist_ok=True)

    features_df = load_features()

    rows = []

    print("\n========== Rule Robustness Test ==========")
    print(f"Rows: {len(features_df)}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.2%}")
    print("Rules: strict / balanced / volume_safe")
    print("==========================================\n")

    for tp_pct in TP_LIST:
        for sl_pct in SL_LIST:
            for horizon in HORIZON_LIST:
                labeled = create_trade_label(
                    df=features_df.copy(),
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    horizon=horizon,
                )

                labeled = labeled.sort_values("timestamp").reset_index(drop=True)
                labeled["bar_index"] = labeled.index.astype(int)
                labeled["label_exit_index"] = labeled["label_exit_index"].astype(int)

                rule_masks = build_rule_masks(labeled)

                for rule_name, mask in rule_masks.items():
                    result = evaluate_rule(
                        labeled_df=labeled,
                        rule_name=rule_name,
                        mask=mask,
                        tp_pct=tp_pct,
                        sl_pct=sl_pct,
                        horizon=horizon,
                    )

                    rows.append(result)

                    print(
                        f"{rule_name:<30} | "
                        f"TP={tp_pct:.2%} | "
                        f"SL={sl_pct:.2%} | "
                        f"H={horizon:<2} | "
                        f"Trades={result['trades']:<3} | "
                        f"WR={result['win_rate']:.2%} | "
                        f"BE={result['breakeven_win_rate']:.2%} | "
                        f"PF={result['profit_factor']:.3f} | "
                        f"Return={result['final_return']:.2%} | "
                        f"DD={result['max_drawdown']:.2%}"
                    )

    report = pd.DataFrame(rows)

    report["is_profitable"] = (
        (report["profit_factor"] > 1.0)
        & (report["final_return"] > 0)
        & (report["win_rate"] > report["breakeven_win_rate"])
    )

    report = report.sort_values(
        ["score", "profit_factor", "win_rate"],
        ascending=False,
    )

    report.to_csv(REPORT_PATH, index=False)

    print("\n========== Top Robustness Results ==========")

    show_cols = [
        "rule_name",
        "tp_pct",
        "sl_pct",
        "horizon",
        "trades",
        "wins",
        "losses",
        "win_rate",
        "breakeven_win_rate",
        "profit_factor",
        "expectancy",
        "final_return",
        "max_drawdown",
        "avg_exit_bars",
        "is_profitable",
        "score",
    ]

    display_df = report[show_cols].head(30).copy()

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

    print("\n========== Rule Stability Summary ==========")

    stability = (
        report.groupby("rule_name")
        .agg(
            tested_setups=("rule_name", "count"),
            profitable_setups=("is_profitable", "sum"),
            avg_win_rate=("win_rate", "mean"),
            avg_profit_factor=("profit_factor", "mean"),
            avg_final_return=("final_return", "mean"),
            avg_trades=("trades", "mean"),
        )
        .reset_index()
    )

    stability["profitable_ratio"] = (
        stability["profitable_setups"] / stability["tested_setups"]
    )

    stability = stability.sort_values(
        ["profitable_ratio", "avg_profit_factor", "avg_win_rate"],
        ascending=False,
    )

    display_stability = stability.copy()

    for col in ["avg_win_rate", "avg_final_return", "profitable_ratio"]:
        display_stability[col] = display_stability[col].map(lambda x: f"{x:.2%}")

    display_stability["avg_profit_factor"] = display_stability["avg_profit_factor"].map(lambda x: f"{x:.3f}")
    display_stability["avg_trades"] = display_stability["avg_trades"].map(lambda x: f"{x:.2f}")

    print(display_stability.to_string(index=False))

    print("\nSaved report:")
    print(REPORT_PATH)


if __name__ == "__main__":
    run_rule_robustness_test()