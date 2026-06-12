import os
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)


# =========================================================
# Fixed strategy settings
# =========================================================

TP_PCT = 0.01
SL_PCT = 0.015
HORIZON = 72

TEST_YEARS = [2023, 2024, 2025, 2026]

TRADES_REPORT_PATH = "reports/walk_forward_rule_trades.csv"
FOLDS_REPORT_PATH = "reports/walk_forward_rule_folds.csv"
SUMMARY_REPORT_PATH = "reports/walk_forward_rule_summary.csv"


def load_features() -> pd.DataFrame:
    """تحميل بيانات الخصائص وترتيبها زمنيًا."""

    features_path = os.path.join(
        PROCESSED_DATA_PATH,
        "features.csv",
    )

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"File not found: {features_path}\n"
            "Run first: python -m src.feature_engineering"
        )

    df = pd.read_csv(
        features_path,
        parse_dates=["timestamp"],
    )

    required_columns = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "macd",
        "macd_signal",
        "mfi_14",
        "bb_position",
        "liquidity_sweep_low_20",
        "volume_zscore_50",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    df = (
        df.sort_values("timestamp")
        .drop_duplicates(
            subset=["timestamp"],
            keep="last",
        )
        .reset_index(drop=True)
        .copy()
    )

    df["bar_index"] = df.index.astype(int)

    return df


def build_rule_masks(
    df: pd.DataFrame,
) -> Dict[str, pd.Series]:
    """إنشاء إشارات قواعد التداول الثلاث."""

    macd_bullish = (
        df["macd"] > df["macd_signal"]
    )

    sweep_low = (
        df["liquidity_sweep_low_20"] == 1
    )

    rules = {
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

    return {
        rule_name: mask.fillna(False)
        for rule_name, mask in rules.items()
    }


def simulate_rule(
    df: pd.DataFrame,
    rule_name: str,
    signal_mask: pd.Series,
) -> pd.DataFrame:
    """
    محاكاة واقعية للصفقات.

    1. تتكون الإشارة بعد إغلاق شمعة signal_index.
    2. يتم الدخول عند افتتاح الشمعة التالية.
    3. يتم فحص TP وSL بداية من شمعة الدخول.
    4. إذا تحقق TP وSL داخل الشمعة نفسها نفترض الخسارة.
    5. إذا لم يتحقق أي منهما نخرج عند نهاية Horizon.
    6. لا يتم فتح صفقة جديدة أثناء وجود صفقة مفتوحة.
    """

    round_trip_cost = 2 * (
        FEE_RATE_PER_SIDE
        + SLIPPAGE_PER_SIDE
    )

    signal_indexes = np.flatnonzero(
        signal_mask.to_numpy(dtype=bool)
    )

    trades = []
    last_exit_index = -1
    total_rows = len(df)

    for signal_index in signal_indexes:
        # الإشارة لا تصبح معروفة إلا بعد إغلاق الشمعة.
        # لذلك يتم الدخول عند افتتاح الشمعة التالية.
        entry_index = signal_index + 1

        # منع تداخل الصفقات.
        if entry_index <= last_exit_index:
            continue

        # آخر شمعة داخل مدة الصفقة.
        final_possible_exit = (
            entry_index + HORIZON - 1
        )

        # تجاهل الإشارة إذا لم توجد بيانات مستقبلية كافية.
        if final_possible_exit >= total_rows:
            continue

        entry_price = float(
            df.iloc[entry_index]["open"]
        )

        if (
            not np.isfinite(entry_price)
            or entry_price <= 0
        ):
            continue

        take_profit_price = entry_price * (
            1 + TP_PCT
        )

        stop_loss_price = entry_price * (
            1 - SL_PCT
        )

        # الحالة الافتراضية هي الخروج عند انتهاء Horizon.
        exit_index = final_possible_exit

        exit_price = float(
            df.iloc[exit_index]["close"]
        )

        exit_reason = "timeout"

        gross_return = (
            exit_price / entry_price
        ) - 1

        # فحص حركة السعر بداية من شمعة الدخول نفسها،
        # لأن الدخول تم عند افتتاحها.
        for future_index in range(
            entry_index,
            final_possible_exit + 1,
        ):
            row = df.iloc[future_index]

            future_high = float(
                row["high"]
            )

            future_low = float(
                row["low"]
            )

            hit_tp = (
                future_high >= take_profit_price
            )

            hit_sl = (
                future_low <= stop_loss_price
            )

            if hit_tp and hit_sl:
                # لا نعرف أيهما تحقق أولًا داخل الشمعة.
                # نستخدم السيناريو المحافظ ونعتبرها خسارة.
                exit_index = future_index
                exit_price = stop_loss_price
                exit_reason = "both_hit_assume_sl"
                gross_return = -SL_PCT
                break

            if hit_tp:
                exit_index = future_index
                exit_price = take_profit_price
                exit_reason = "take_profit"
                gross_return = TP_PCT
                break

            if hit_sl:
                exit_index = future_index
                exit_price = stop_loss_price
                exit_reason = "stop_loss"
                gross_return = -SL_PCT
                break

        net_return = (
            gross_return - round_trip_cost
        )

        bars_held = (
            exit_index - entry_index + 1
        )

        trades.append(
            {
                "rule_name": rule_name,

                "signal_index": signal_index,
                "signal_timestamp": df.iloc[
                    signal_index
                ]["timestamp"],

                "entry_index": entry_index,
                "entry_timestamp": df.iloc[
                    entry_index
                ]["timestamp"],

                "exit_index": exit_index,
                "exit_timestamp": df.iloc[
                    exit_index
                ]["timestamp"],

                "entry_price": entry_price,
                "exit_price": exit_price,

                "take_profit_price": take_profit_price,
                "stop_loss_price": stop_loss_price,

                "bars_held": bars_held,
                "exit_reason": exit_reason,

                "gross_return": gross_return,
                "trading_cost": round_trip_cost,
                "net_return": net_return,
            }
        )

        last_exit_index = exit_index

    trades_df = pd.DataFrame(trades)

    if not trades_df.empty:
        trades_df["entry_year"] = (
            trades_df["entry_timestamp"].dt.year
        )

        trades_df["result"] = np.select(
            [
                trades_df["net_return"] > 0,
                trades_df["net_return"] < 0,
            ],
            [
                "win",
                "loss",
            ],
            default="flat",
        )

    return trades_df


def calculate_max_drawdown(
    returns: pd.Series,
) -> float:
    """حساب أكبر هبوط في منحنى رأس المال."""

    if returns.empty:
        return 0.0

    equity = (
        1 + returns
    ).cumprod()

    running_max = equity.cummax()

    drawdown = (
        equity / running_max
    ) - 1

    return float(
        drawdown.min()
    )


def calculate_metrics(
    trades: pd.DataFrame,
) -> dict:
    """حساب مؤشرات أداء الصفقات."""

    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "flat_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "final_return": 0.0,
            "max_drawdown": 0.0,
            "avg_bars_held": 0.0,
            "tp_exits": 0,
            "sl_exits": 0,
            "both_hit_exits": 0,
            "timeout_exits": 0,
        }

    trades = (
        trades.sort_values(
            "entry_timestamp"
        )
        .copy()
    )

    positive = trades[
        trades["net_return"] > 0
    ]

    negative = trades[
        trades["net_return"] < 0
    ]

    flat = trades[
        trades["net_return"] == 0
    ]

    total_trades = len(trades)
    wins = len(positive)
    losses = len(negative)

    win_rate = (
        wins / total_trades
        if total_trades > 0
        else 0.0
    )

    gross_profit = positive[
        "net_return"
    ].sum()

    gross_loss = abs(
        negative["net_return"].sum()
    )

    if gross_loss > 0:
        profit_factor = (
            gross_profit / gross_loss
        )

    elif gross_profit > 0:
        profit_factor = float("inf")

    else:
        profit_factor = 0.0

    expectancy = float(
        trades["net_return"].mean()
    )

    equity = (
        1 + trades["net_return"]
    ).cumprod()

    final_return = float(
        equity.iloc[-1] - 1
    )

    max_drawdown = calculate_max_drawdown(
        trades["net_return"]
    )

    exit_counts = (
        trades["exit_reason"]
        .value_counts()
        .to_dict()
    )

    return {
        "trades": total_trades,
        "wins": wins,
        "losses": losses,
        "flat_trades": len(flat),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "final_return": final_return,
        "max_drawdown": max_drawdown,

        "avg_bars_held": float(
            trades["bars_held"].mean()
        ),

        "tp_exits": exit_counts.get(
            "take_profit",
            0,
        ),

        "sl_exits": exit_counts.get(
            "stop_loss",
            0,
        ),

        "both_hit_exits": exit_counts.get(
            "both_hit_assume_sl",
            0,
        ),

        "timeout_exits": exit_counts.get(
            "timeout",
            0,
        ),
    }


def build_walk_forward_folds(
    all_trades: pd.DataFrame,
    rule_name: str,
) -> list[dict]:
    """
    عرض نتائج كل سنة اختبار بشكل منفصل.

    صفقات السنوات السابقة تمثل فترة البحث،
    وصفقات السنة الحالية تمثل فترة الاختبار.
    """

    fold_rows = []

    for test_year in TEST_YEARS:
        research_trades = all_trades[
            all_trades["entry_year"] < test_year
        ].copy()

        test_trades = all_trades[
            all_trades["entry_year"] == test_year
        ].copy()

        if test_trades.empty:
            continue

        research_metrics = calculate_metrics(
            research_trades
        )

        test_metrics = calculate_metrics(
            test_trades
        )

        fold_row = {
            "rule_name": rule_name,

            "research_end_year": (
                test_year - 1
            ),

            "test_year": test_year,

            "research_trades": (
                research_metrics["trades"]
            ),

            "research_win_rate": (
                research_metrics["win_rate"]
            ),

            "research_profit_factor": (
                research_metrics["profit_factor"]
            ),

            "research_return": (
                research_metrics["final_return"]
            ),

            "test_trades": (
                test_metrics["trades"]
            ),

            "test_wins": (
                test_metrics["wins"]
            ),

            "test_losses": (
                test_metrics["losses"]
            ),

            "test_win_rate": (
                test_metrics["win_rate"]
            ),

            "test_profit_factor": (
                test_metrics["profit_factor"]
            ),

            "test_expectancy": (
                test_metrics["expectancy"]
            ),

            "test_return": (
                test_metrics["final_return"]
            ),

            "test_max_drawdown": (
                test_metrics["max_drawdown"]
            ),

            "test_avg_bars_held": (
                test_metrics["avg_bars_held"]
            ),

            "test_timeout_exits": (
                test_metrics["timeout_exits"]
            ),
        }

        fold_rows.append(
            fold_row
        )

    return fold_rows


def run_walk_forward_test() -> None:
    """تشغيل الاختبار وحفظ التقارير."""

    os.makedirs(
        "reports",
        exist_ok=True,
    )

    df = load_features()
    rule_masks = build_rule_masks(df)

    all_trade_frames = []
    fold_rows = []
    summary_rows = []

    round_trip_cost = 2 * (
        FEE_RATE_PER_SIDE
        + SLIPPAGE_PER_SIDE
    )

    print(
        "\n========== Walk-Forward Rule Test =========="
    )

    print(f"Rows: {len(df)}")
    print(f"TP: {TP_PCT:.2%}")
    print(f"SL: {SL_PCT:.2%}")
    print(f"Horizon: {HORIZON}")

    print(
        f"Round-trip cost: "
        f"{round_trip_cost:.2%}"
    )

    print(
        "Signal: candle close"
    )

    print(
        "Entry: next candle open"
    )

    print(
        "Timeout trades: included using "
        "the horizon closing price"
    )

    print(
        "No-overlap position simulation: ON"
    )

    print(
        "============================================\n"
    )

    for rule_name, signal_mask in rule_masks.items():
        trades = simulate_rule(
            df=df,
            rule_name=rule_name,
            signal_mask=signal_mask,
        )

        if trades.empty:
            print(
                f"{rule_name}: no trades found."
            )
            continue

        all_trade_frames.append(
            trades
        )

        current_folds = build_walk_forward_folds(
            all_trades=trades,
            rule_name=rule_name,
        )

        fold_rows.extend(
            current_folds
        )

        forward_trades = trades[
            trades["entry_year"].isin(
                TEST_YEARS
            )
        ].copy()

        metrics = calculate_metrics(
            forward_trades
        )

        summary_rows.append(
            {
                "rule_name": rule_name,

                "test_period": (
                    f"{min(TEST_YEARS)}-"
                    f"{max(TEST_YEARS)}"
                ),

                **metrics,
            }
        )

    if all_trade_frames:
        trades_report = pd.concat(
            all_trade_frames,
            ignore_index=True,
        )

    else:
        trades_report = pd.DataFrame()

    folds_report = pd.DataFrame(
        fold_rows
    )

    summary_report = pd.DataFrame(
        summary_rows
    )

    if not trades_report.empty:
        trades_report = (
            trades_report.sort_values(
                [
                    "rule_name",
                    "entry_timestamp",
                ]
            )
        )

        trades_report.to_csv(
            TRADES_REPORT_PATH,
            index=False,
        )

    if not folds_report.empty:
        folds_report = (
            folds_report.sort_values(
                [
                    "rule_name",
                    "test_year",
                ]
            )
        )

        folds_report.to_csv(
            FOLDS_REPORT_PATH,
            index=False,
        )

    if not summary_report.empty:
        summary_report = (
            summary_report.sort_values(
                [
                    "profit_factor",
                    "win_rate",
                    "final_return",
                ],
                ascending=False,
            )
        )

        summary_report.to_csv(
            SUMMARY_REPORT_PATH,
            index=False,
        )

    print(
        "========== Walk-Forward Yearly Results =========="
    )

    if folds_report.empty:
        print(
            "No fold results found."
        )

    else:
        yearly_display = (
            folds_report.copy()
        )

        percentage_columns = [
            "research_win_rate",
            "research_return",
            "test_win_rate",
            "test_expectancy",
            "test_return",
            "test_max_drawdown",
        ]

        for column in percentage_columns:
            yearly_display[column] = (
                yearly_display[column]
                .map(
                    lambda value: f"{value:.2%}"
                )
            )

        for column in [
            "research_profit_factor",
            "test_profit_factor",
        ]:
            yearly_display[column] = (
                yearly_display[column]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                .map(
                    lambda value: (
                        "INF"
                        if pd.isna(value)
                        else f"{value:.3f}"
                    )
                )
            )

        yearly_display[
            "test_avg_bars_held"
        ] = yearly_display[
            "test_avg_bars_held"
        ].map(
            lambda value: f"{value:.2f}"
        )

        print(
            yearly_display.to_string(
                index=False
            )
        )

    print(
        "\n========== Forward Summary =========="
    )

    if summary_report.empty:
        print(
            "No summary results found."
        )

    else:
        summary_display = (
            summary_report.copy()
        )

        for column in [
            "win_rate",
            "expectancy",
            "final_return",
            "max_drawdown",
        ]:
            summary_display[column] = (
                summary_display[column]
                .map(
                    lambda value: f"{value:.2%}"
                )
            )

        summary_display[
            "profit_factor"
        ] = summary_display[
            "profit_factor"
        ].replace(
            [np.inf, -np.inf],
            np.nan,
        ).map(
            lambda value: (
                "INF"
                if pd.isna(value)
                else f"{value:.3f}"
            )
        )

        summary_display[
            "avg_bars_held"
        ] = summary_display[
            "avg_bars_held"
        ].map(
            lambda value: f"{value:.2f}"
        )

        print(
            summary_display.to_string(
                index=False
            )
        )

    print("\nSaved reports:")
    print(TRADES_REPORT_PATH)
    print(FOLDS_REPORT_PATH)
    print(SUMMARY_REPORT_PATH)


if __name__ == "__main__":
    run_walk_forward_test()