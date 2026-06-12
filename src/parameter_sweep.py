import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.labeling import create_trade_label
from src.train_model import get_feature_columns, time_split
from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


def evaluate_threshold(
    df: pd.DataFrame,
    threshold: float,
    tp_pct: float,
    sl_pct: float,
) -> dict:
    trades = df[df["probability"] >= threshold].copy()

    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "expectancy": 0,
            "max_drawdown": 0,
            "final_return": 0,
        }

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    trades["result"] = trades["label"].apply(
        lambda x: "win" if int(x) == 1 else "loss"
    )

    trades["gross_pnl_pct"] = trades["label"].apply(
        lambda x: tp_pct if int(x) == 1 else -sl_pct
    )

    trades["pnl_pct"] = trades["gross_pnl_pct"] - round_trip_cost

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
        "trades": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "max_drawdown": max_drawdown,
        "final_return": final_return,
    }


def find_best_threshold(
    validation_df: pd.DataFrame,
    tp_pct: float,
    sl_pct: float,
) -> tuple[float, dict]:
    min_probability = validation_df["probability"].min()
    max_probability = validation_df["probability"].max()

    thresholds = np.arange(
        max(0.01, min_probability),
        min(0.99, max_probability) + 0.001,
        0.001,
    )

    best_threshold = None
    best_result = None

    for threshold in thresholds:
        result = evaluate_threshold(
            df=validation_df,
            threshold=threshold,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
        )

        if result["trades"] < 50:
            continue

        if best_result is None:
            best_threshold = threshold
            best_result = result
            continue

        better_profit_factor = result["profit_factor"] > best_result["profit_factor"]

        same_profit_factor_better_return = (
            result["profit_factor"] == best_result["profit_factor"]
            and result["final_return"] > best_result["final_return"]
        )

        if better_profit_factor or same_profit_factor_better_return:
            best_threshold = threshold
            best_result = result

    if best_result is None:
        return None, None

    return best_threshold, best_result


def train_and_evaluate(tp_pct: float, sl_pct: float, horizon: int) -> dict:
    print("\n==================================================")
    print(f"Testing setup: TP={tp_pct:.4f}, SL={sl_pct:.4f}, Horizon={horizon}")
    print("==================================================")

    features_path = f"{PROCESSED_DATA_PATH}/features.csv"
    features_df = pd.read_csv(features_path, parse_dates=["timestamp"])

    labeled_df = create_trade_label(
        df=features_df.copy(),
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        horizon=horizon,
    )

    if len(labeled_df) < 1000:
        print("Skipped: not enough labeled data.")
        return None

    label_counts = labeled_df["label"].value_counts().to_dict()
    print(f"Label distribution: {label_counts}")

    train_df, valid_df, test_df = time_split(labeled_df)

    feature_cols = get_feature_columns(labeled_df)

    X_train = train_df[feature_cols]
    y_train = train_df["label"]

    X_valid = valid_df[feature_cols]
    y_valid = valid_df["label"]

    X_test = test_df[feature_cols]

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        class_weight="balanced",
        force_col_wise=True,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=40, verbose=False),
        ],
    )

    valid_df = valid_df.copy()
    test_df = test_df.copy()

    valid_df["probability"] = model.predict_proba(X_valid)[:, 1]
    test_df["probability"] = model.predict_proba(X_test)[:, 1]

    selected_threshold, validation_result = find_best_threshold(
        validation_df=valid_df,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
    )

    if selected_threshold is None:
        print("No valid threshold found.")
        return None

    test_result = evaluate_threshold(
        df=test_df,
        threshold=selected_threshold,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
    )

    result = {
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "horizon": horizon,
        "threshold": selected_threshold,

        "validation_trades": validation_result["trades"],
        "validation_win_rate": validation_result["win_rate"],
        "validation_profit_factor": validation_result["profit_factor"],
        "validation_expectancy": validation_result["expectancy"],
        "validation_max_drawdown": validation_result["max_drawdown"],
        "validation_final_return": validation_result["final_return"],

        "test_trades": test_result["trades"],
        "test_win_rate": test_result["win_rate"],
        "test_profit_factor": test_result["profit_factor"],
        "test_expectancy": test_result["expectancy"],
        "test_max_drawdown": test_result["max_drawdown"],
        "test_final_return": test_result["final_return"],
    }

    print("Selected threshold:", round(selected_threshold, 6))
    print("Validation PF:", round(validation_result["profit_factor"], 3))
    print("Test PF:", round(test_result["profit_factor"], 3))
    print("Test Final Return:", f"{test_result['final_return']:.2%}")
    print("Test Trades:", test_result["trades"])

    return result


def run_parameter_sweep():
    print("\n========== Parameter Sweep With Costs ==========")
    print(f"Fee per side: {FEE_RATE_PER_SIDE:.4%}")
    print(f"Slippage per side: {SLIPPAGE_PER_SIDE:.4%}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.4%}")
    print("================================================")

    tp_values = [0.01, 0.015, 0.02, 0.03]
    sl_values = [0.005, 0.0075, 0.01, 0.015]
    horizon_values = [12, 24, 48]

    results = []

    for tp_pct in tp_values:
        for sl_pct in sl_values:
            if tp_pct <= sl_pct:
                continue

            for horizon in horizon_values:
                result = train_and_evaluate(
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    horizon=horizon,
                )

                if result is not None:
                    results.append(result)

    os.makedirs("reports", exist_ok=True)

    results_df = pd.DataFrame(results)

    output_path = "reports/parameter_sweep_results_with_costs.csv"
    results_df.to_csv(output_path, index=False)

    if results_df.empty:
        print("No results generated.")
        return

    ranked = results_df.sort_values(
        by=["test_profit_factor", "test_final_return", "test_trades"],
        ascending=[False, False, False],
    )

    print("\n========== Top Parameter Sweep Results With Costs ==========")
    print(
        ranked[
            [
                "tp_pct",
                "sl_pct",
                "horizon",
                "threshold",
                "validation_profit_factor",
                "test_profit_factor",
                "test_win_rate",
                "test_trades",
                "test_max_drawdown",
                "test_final_return",
            ]
        ].head(20)
    )
    print("============================================================")

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    run_parameter_sweep()