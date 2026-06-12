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
# Research settings
# ==============================

RESEARCH_TP_PCT = 0.01
RESEARCH_SL_PCT = 0.015
RESEARCH_HORIZON = 72

MIN_TRADES_SINGLE = 30
MIN_TRADES_COMBO = 20

REPORT_SINGLE_PATH = "reports/indicator_single_report.csv"
REPORT_COMBO_PATH = "reports/indicator_combo_report.csv"


def calculate_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def prepare_research_dataset() -> pd.DataFrame:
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

    labeled["bar_index"] = labeled["entry_bar_index"].astype(int)
    labeled["label_exit_index"] = labeled["label_exit_index"].astype(int)
    labeled["exit_bars"] = labeled["label_exit_index"] - labeled["bar_index"]

    return labeled


def apply_no_overlap(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """
    يمنع تكرار BUY داخل صفقة مفتوحة.
    إذا دخلنا صفقة، نتجاهل أي إشارات جديدة حتى يصل وقت الخروج.
    """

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


def evaluate_condition(
    df: pd.DataFrame,
    condition_name: str,
    mask: pd.Series,
    min_trades: int,
) -> dict:
    trades = apply_no_overlap(df, mask)

    if len(trades) < min_trades:
        return {
            "condition": condition_name,
            "trades": len(trades),
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "final_return": 0.0,
            "max_drawdown": 0.0,
            "avg_exit_bars": 0.0,
            "score": -999.0,
        }

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    trades["pnl_pct"] = np.where(
        trades["label"] == 1,
        RESEARCH_TP_PCT - round_trip_cost,
        -RESEARCH_SL_PCT - round_trip_cost,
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
    score += win_rate * 6.0
    score += profit_factor * 1.5
    score += expectancy * 100.0
    score += final_return * 2.0
    score -= abs(max_drawdown) * 4.0

    if total_trades < 50:
        score -= 0.5

    return {
        "condition": condition_name,
        "trades": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "final_return": final_return,
        "max_drawdown": max_drawdown,
        "avg_exit_bars": avg_exit_bars,
        "score": score,
    }


def build_conditions(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """
    هنا نكتب شروط المؤشرات.
    كل شرط يمثل فكرة دخول ممكنة.
    """

    conditions = []

    conditions.append(("rsi_14_below_30", df["rsi_14"] < 30))
    conditions.append(("rsi_14_below_35", df["rsi_14"] < 35))
    conditions.append(("rsi_14_below_40", df["rsi_14"] < 40))
    conditions.append(("rsi_14_above_50", df["rsi_14"] > 50))
    conditions.append(("rsi_14_between_40_60", df["rsi_14"].between(40, 60)))

    conditions.append(("close_above_ema_20", df["close"] > df["ema_20"]))
    conditions.append(("close_above_ema_50", df["close"] > df["ema_50"]))
    conditions.append(("close_above_ema_200", df["close"] > df["ema_200"]))
    conditions.append(("ema_20_above_ema_50", df["ema_20"] > df["ema_50"]))
    conditions.append(("ema_50_above_ema_200", df["ema_50"] > df["ema_200"]))

    conditions.append(("macd_above_signal", df["macd"] > df["macd_signal"]))
    conditions.append(("macd_diff_positive", df["macd_diff"] > 0))
    conditions.append(("macd_diff_strong_positive", df["macd_diff"] > df["macd_diff"].rolling(100).quantile(0.70)))

    conditions.append(("bb_position_below_20", df["bb_position"] < 0.20))
    conditions.append(("bb_position_below_35", df["bb_position"] < 0.35))
    conditions.append(("bb_position_above_50", df["bb_position"] > 0.50))
    conditions.append(("bb_width_high", df["bb_width"] > df["bb_width"].rolling(100).quantile(0.70)))

    conditions.append(("adx_above_20", df["adx_14"] > 20))
    conditions.append(("adx_above_25", df["adx_14"] > 25))
    conditions.append(("adx_above_30", df["adx_14"] > 30))

    conditions.append(("stoch_rsi_below_20", df["stoch_rsi"] < 0.20))
    conditions.append(("stoch_rsi_below_30", df["stoch_rsi"] < 0.30))
    conditions.append(("stoch_rsi_above_50", df["stoch_rsi"] > 0.50))

    conditions.append(("cci_below_minus_100", df["cci_20"] < -100))
    conditions.append(("cci_above_0", df["cci_20"] > 0))
    conditions.append(("cci_above_100", df["cci_20"] > 100))

    conditions.append(("mfi_below_30", df["mfi_14"] < 30))
    conditions.append(("mfi_below_40", df["mfi_14"] < 40))
    conditions.append(("mfi_above_50", df["mfi_14"] > 50))

    conditions.append(("volume_ratio_20_above_1_2", df["volume_ratio_20"] > 1.2))
    conditions.append(("volume_ratio_20_above_1_5", df["volume_ratio_20"] > 1.5))
    conditions.append(("volume_zscore_50_above_1", df["volume_zscore_50"] > 1.0))

    conditions.append(("near_low_20", df["is_near_low_20"] == 1))
    conditions.append(("near_high_20", df["is_near_high_20"] == 1))
    conditions.append(("liquidity_sweep_low_20", df["liquidity_sweep_low_20"] == 1))
    conditions.append(("liquidity_sweep_high_20", df["liquidity_sweep_high_20"] == 1))
    conditions.append(("breakout_high_50", df["breakout_high_50"] == 1))
    conditions.append(("breakdown_low_50", df["breakdown_low_50"] == 1))

    conditions.append(("btc_return_24_positive", df["btc_return_24"] > 0))
    conditions.append(("eth_return_24_positive", df["eth_return_24"] > 0))
    conditions.append(("trb_outperform_btc_24", df["trb_vs_btc_return_24"] > 0))
    conditions.append(("trb_outperform_eth_24", df["trb_vs_eth_return_24"] > 0))

    clean_conditions = []
    for name, mask in conditions:
        clean_conditions.append((name, mask.fillna(False)))

    return clean_conditions


def run_single_indicator_research(df: pd.DataFrame, conditions: list) -> pd.DataFrame:
    rows = []

    for name, mask in conditions:
        result = evaluate_condition(
            df=df,
            condition_name=name,
            mask=mask,
            min_trades=MIN_TRADES_SINGLE,
        )
        rows.append(result)

    report = pd.DataFrame(rows)
    report = report.sort_values(
        ["score", "win_rate", "profit_factor"],
        ascending=False,
    )

    return report


def run_combo_indicator_research(df: pd.DataFrame, conditions: list) -> pd.DataFrame:
    rows = []

    for (name_a, mask_a), (name_b, mask_b) in combinations(conditions, 2):
        combo_name = f"{name_a}__AND__{name_b}"
        combo_mask = mask_a & mask_b

        result = evaluate_condition(
            df=df,
            condition_name=combo_name,
            mask=combo_mask,
            min_trades=MIN_TRADES_COMBO,
        )

        rows.append(result)

    report = pd.DataFrame(rows)
    report = report.sort_values(
        ["score", "win_rate", "profit_factor"],
        ascending=False,
    )

    return report


def print_top_results(title: str, report: pd.DataFrame, n: int = 15) -> None:
    print(f"\n========== {title} ==========")

    columns = [
        "condition",
        "trades",
        "wins",
        "losses",
        "win_rate",
        "profit_factor",
        "expectancy",
        "final_return",
        "max_drawdown",
        "avg_exit_bars",
        "score",
    ]

    display_df = report[columns].head(n).copy()

    for col in ["win_rate", "expectancy", "final_return", "max_drawdown"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.2%}")

    display_df["profit_factor"] = display_df["profit_factor"].map(lambda x: f"{x:.3f}")
    display_df["avg_exit_bars"] = display_df["avg_exit_bars"].map(lambda x: f"{x:.2f}")
    display_df["score"] = display_df["score"].map(lambda x: f"{x:.3f}")

    print(display_df.to_string(index=False))


def run_indicator_research() -> None:
    os.makedirs("reports", exist_ok=True)

    print("\n========== Indicator Research Engine ==========")
    print(f"Target profit: {RESEARCH_TP_PCT:.2%}")
    print(f"Stop loss: {RESEARCH_SL_PCT:.2%}")
    print(f"Horizon: {RESEARCH_HORIZON} candles")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.2%}")
    print("No-overlap mode: ON")
    print("================================================\n")

    df = prepare_research_dataset()

    print(f"Rows after labeling: {len(df)}")
    print("\nLabel distribution:")
    print(df["label"].value_counts(normalize=False))
    print(df["label"].value_counts(normalize=True))

    conditions = build_conditions(df)

    single_report = run_single_indicator_research(df, conditions)
    combo_report = run_combo_indicator_research(df, conditions)

    single_report.to_csv(REPORT_SINGLE_PATH, index=False)
    combo_report.to_csv(REPORT_COMBO_PATH, index=False)

    print_top_results("Top Single Indicator Conditions", single_report)
    print_top_results("Top Two-Indicator Combinations", combo_report)

    print("\nSaved reports:")
    print(REPORT_SINGLE_PATH)
    print(REPORT_COMBO_PATH)


if __name__ == "__main__":
    run_indicator_research()