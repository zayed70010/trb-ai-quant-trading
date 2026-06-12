import os
from itertools import combinations

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)
from src.labeling import create_trade_label


# ==============================
# Best target setup from research
# ==============================

RESEARCH_TP_PCT = 0.01
RESEARCH_SL_PCT = 0.015
RESEARCH_HORIZON = 72

MIN_TRADES = 20
REPORT_PATH = "reports/base_filter_report.csv"


def calculate_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def prepare_dataset() -> pd.DataFrame:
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
        tp_pct=RESEARCH_TP_PCT,
        sl_pct=RESEARCH_SL_PCT,
        horizon=RESEARCH_HORIZON,
    )

    labeled = (
        labeled.sort_values("timestamp")
        .reset_index(drop=True)
    )

    # استخدام أرقام الشموع الأصلية قبل حذف الصفوف
    labeled["bar_index"] = labeled["entry_bar_index"].astype(int)
    labeled["label_exit_index"] = labeled["label_exit_index"].astype(int)
    labeled["exit_bars"] = labeled["label_exit_bars"].astype(int)

    return labeled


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


def evaluate_mask(
    df: pd.DataFrame,
    base_name: str,
    filter_name: str,
    mask: pd.Series,
) -> dict:
    trades = apply_no_overlap(df, mask)

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    net_win = RESEARCH_TP_PCT - round_trip_cost
    net_loss = RESEARCH_SL_PCT + round_trip_cost

    breakeven_win_rate = net_loss / (net_win + net_loss)

    if len(trades) < MIN_TRADES:
        return {
            "base_condition": base_name,
            "filter_set": filter_name,
            "trades": len(trades),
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
    avg_exit_bars = trades["exit_bars"].mean()

    score = 0.0
    score += win_rate * 5.0
    score += profit_factor * 4.0
    score += expectancy * 200.0
    score += final_return * 2.0
    score -= abs(max_drawdown) * 3.0

    if win_rate < breakeven_win_rate:
        score -= 2.0

    if profit_factor < 1.0:
        score -= 2.0

    if total_trades < 30:
        score -= 0.5

    return {
        "base_condition": base_name,
        "filter_set": filter_name,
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


def add_condition(conditions: list, name: str, mask: pd.Series) -> None:
    conditions.append((name, mask.fillna(False)))


def build_base_conditions(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    bases = []

    add_condition(
        bases,
        "macd_above_signal__AND__liquidity_sweep_low_20",
        (df["macd"] > df["macd_signal"]) & (df["liquidity_sweep_low_20"] == 1),
    )

    add_condition(
        bases,
        "macd_diff_positive__AND__liquidity_sweep_low_20",
        (df["macd_diff"] > 0) & (df["liquidity_sweep_low_20"] == 1),
    )

    add_condition(
        bases,
        "macd_diff_strong_positive__AND__liquidity_sweep_low_20",
        (
            df["macd_diff"]
            > df["macd_diff"].rolling(100).quantile(0.70)
        )
        & (df["liquidity_sweep_low_20"] == 1),
    )

    return bases


def build_extra_filters(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    filters = []

    add_condition(filters, "btc_return_24_positive", df["btc_return_24"] > 0)
    add_condition(filters, "eth_return_24_positive", df["eth_return_24"] > 0)
    add_condition(filters, "trb_outperform_btc_24", df["trb_vs_btc_return_24"] > 0)
    add_condition(filters, "trb_outperform_eth_24", df["trb_vs_eth_return_24"] > 0)

    add_condition(filters, "rsi_14_above_50", df["rsi_14"] > 50)
    add_condition(filters, "rsi_14_between_40_60", df["rsi_14"].between(40, 60))
    add_condition(filters, "rsi_14_below_40", df["rsi_14"] < 40)

    add_condition(filters, "close_above_ema_20", df["close"] > df["ema_20"])
    add_condition(filters, "close_above_ema_50", df["close"] > df["ema_50"])
    add_condition(filters, "close_above_ema_200", df["close"] > df["ema_200"])
    add_condition(filters, "ema_20_above_ema_50", df["ema_20"] > df["ema_50"])
    add_condition(filters, "ema_50_above_ema_200", df["ema_50"] > df["ema_200"])

    add_condition(filters, "adx_above_20", df["adx_14"] > 20)
    add_condition(filters, "adx_above_25", df["adx_14"] > 25)
    add_condition(filters, "adx_above_30", df["adx_14"] > 30)

    add_condition(filters, "mfi_below_40", df["mfi_14"] < 40)
    add_condition(filters, "mfi_above_50", df["mfi_14"] > 50)

    add_condition(filters, "cci_below_minus_100", df["cci_20"] < -100)
    add_condition(filters, "cci_above_0", df["cci_20"] > 0)
    add_condition(filters, "cci_above_100", df["cci_20"] > 100)

    add_condition(filters, "bb_position_below_35", df["bb_position"] < 0.35)
    add_condition(filters, "bb_position_above_50", df["bb_position"] > 0.50)

    add_condition(filters, "stoch_rsi_below_30", df["stoch_rsi"] < 0.30)
    add_condition(filters, "stoch_rsi_above_50", df["stoch_rsi"] > 0.50)

    # Avoid filters: هذه شروط منع دخول، يعني ندخل فقط إذا الشرط السيئ غير موجود
    add_condition(filters, "avoid_breakout_high_50", df["breakout_high_50"] != 1)
    add_condition(filters, "avoid_breakdown_low_50", df["breakdown_low_50"] != 1)
    add_condition(filters, "avoid_near_high_20", df["is_near_high_20"] != 1)
    add_condition(filters, "avoid_liquidity_sweep_high_20", df["liquidity_sweep_high_20"] != 1)

    add_condition(filters, "avoid_volume_ratio_above_1_2", df["volume_ratio_20"] <= 1.2)
    add_condition(filters, "avoid_volume_ratio_above_1_5", df["volume_ratio_20"] <= 1.5)
    add_condition(filters, "avoid_volume_zscore_above_1", df["volume_zscore_50"] <= 1.0)

    return filters


def run_base_filter_research() -> None:
    os.makedirs("reports", exist_ok=True)

    print("\n========== Base Filter Research ==========")
    print(f"TP: {RESEARCH_TP_PCT:.2%}")
    print(f"SL: {RESEARCH_SL_PCT:.2%}")
    print(f"Horizon: {RESEARCH_HORIZON}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.2%}")
    print("Base idea: MACD bullish + liquidity sweep low")
    print("==========================================\n")

    df = prepare_dataset()

    bases = build_base_conditions(df)
    filters = build_extra_filters(df)

    rows = []

    for base_name, base_mask in bases:
        rows.append(
            evaluate_mask(
                df=df,
                base_name=base_name,
                filter_name="BASE_ONLY",
                mask=base_mask,
            )
        )

        for filter_name, filter_mask in filters:
            rows.append(
                evaluate_mask(
                    df=df,
                    base_name=base_name,
                    filter_name=filter_name,
                    mask=base_mask & filter_mask,
                )
            )

        for (filter_a_name, filter_a_mask), (filter_b_name, filter_b_mask) in combinations(filters, 2):
            combined_name = f"{filter_a_name}__AND__{filter_b_name}"

            rows.append(
                evaluate_mask(
                    df=df,
                    base_name=base_name,
                    filter_name=combined_name,
                    mask=base_mask & filter_a_mask & filter_b_mask,
                )
            )

    report = pd.DataFrame(rows)
    report = report.sort_values(
        ["score", "profit_factor", "win_rate"],
        ascending=False,
    )

    report.to_csv(REPORT_PATH, index=False)

    print("\n========== Top Base Filter Results ==========")

    show_cols = [
        "base_condition",
        "filter_set",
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
        "score",
    ]

    display_df = report[show_cols].head(25).copy()

    for col in [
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
    run_base_filter_research()