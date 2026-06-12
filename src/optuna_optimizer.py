import os
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    FEE_RATE_PER_SIDE,
    SLIPPAGE_PER_SIDE,
)
from src.labeling import create_trade_label
from src.train_model import get_feature_columns, time_split

warnings.filterwarnings("ignore")


N_TRIALS = 40
MIN_VALIDATION_TRADES = 8
MIN_TEST_TRADES = 8

RESULTS_PATH = "reports/optuna_results.csv"
BEST_PARAMS_PATH = "reports/optuna_best_params.txt"


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return float(drawdown.min())


def evaluate_trades(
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
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0,
            "final_return": 0.0,
            "score": -999.0,
        }

    round_trip_cost = 2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE)

    trades["result"] = trades["label"].apply(lambda x: "win" if int(x) == 1 else "loss")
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

    win_rate = win_count / total_trades if total_trades > 0 else 0.0

    gross_profit = wins["pnl_pct"].sum() if win_count > 0 else 0.0
    gross_loss = abs(losses["pnl_pct"].sum()) if loss_count > 0 else 0.0

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = 10.0

    avg_win = wins["pnl_pct"].mean() if win_count > 0 else 0.0
    avg_loss = losses["pnl_pct"].mean() if loss_count > 0 else 0.0

    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
    max_drawdown = calculate_max_drawdown(trades["equity"])
    final_return = trades["cum_pnl_pct"].iloc[-1]

    return {
        "trades": total_trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "expectancy": float(expectancy),
        "max_drawdown": float(max_drawdown),
        "final_return": float(final_return),
    }


def build_score(result: dict) -> float:
    """
    Score متوازن:
    لا نريد أعلى ربح فقط.
    نريد ربح جيد + drawdown أقل + profit factor أفضل + عدد صفقات معقول.
    """

    trades = result["trades"]
    profit_factor = result["profit_factor"]
    final_return = result["final_return"]
    max_drawdown = abs(result["max_drawdown"])
    win_rate = result["win_rate"]
    expectancy = result["expectancy"]

    if trades < MIN_VALIDATION_TRADES:
        return -999.0

    score = 0.0

    score += final_return * 6.0
    score += profit_factor * 1.5
    score += win_rate * 0.8
    score += expectancy * 60.0
    score -= max_drawdown * 4.0

    if profit_factor < 1.0:
        score -= 2.0

    if final_return < 0:
        score -= 2.0

    if trades < 15:
        score -= 0.5

    if trades > 160:
        score -= 0.5

    return float(score)


def train_model_for_trial(
    labeled_df: pd.DataFrame,
    trial: optuna.Trial,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, valid_df, test_df = time_split(labeled_df)

    feature_cols = get_feature_columns(labeled_df)

    X_train = train_df[feature_cols]
    y_train = train_df["label"]

    X_valid = valid_df[feature_cols]
    y_valid = valid_df["label"]

    X_test = test_df[feature_cols]

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=trial.suggest_int("n_estimators", 250, 900, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08),
        num_leaves=trial.suggest_int("num_leaves", 15, 63),
        max_depth=trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 8, 10]),
        subsample=trial.suggest_float("subsample", 0.65, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.65, 1.0),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
        reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.0, 2.0),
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

    valid_out = valid_df.copy()
    test_out = test_df.copy()

    valid_out["probability"] = model.predict_proba(X_valid)[:, 1]
    test_out["probability"] = model.predict_proba(X_test)[:, 1]

    return valid_out, test_out


def objective(trial: optuna.Trial) -> float:
    features_path = f"{PROCESSED_DATA_PATH}/features.csv"
    features_df = pd.read_csv(features_path, parse_dates=["timestamp"])

    tp_pct = trial.suggest_float("take_profit_pct", 0.02, 0.04, step=0.0025)
    sl_pct = trial.suggest_float("stop_loss_pct", 0.0075, 0.025, step=0.0025)
    horizon = trial.suggest_categorical("horizon_candles", [24, 36, 48, 72])
    threshold = trial.suggest_float("probability_threshold", 0.49, 0.56)
    if tp_pct <= sl_pct:
        return -999.0

    labeled_df = create_trade_label(
        df=features_df.copy(),
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        horizon=horizon,
    )

    if len(labeled_df) < 1000:
        return -999.0

    valid_df, test_df = train_model_for_trial(labeled_df, trial)

    validation_result = evaluate_trades(
        df=valid_df,
        threshold=threshold,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
    )

    score = build_score(validation_result)

    trial.set_user_attr("validation_trades", validation_result["trades"])
    trial.set_user_attr("validation_win_rate", validation_result["win_rate"])
    trial.set_user_attr("validation_profit_factor", validation_result["profit_factor"])
    trial.set_user_attr("validation_max_drawdown", validation_result["max_drawdown"])
    trial.set_user_attr("validation_final_return", validation_result["final_return"])

    test_result = evaluate_trades(
        df=test_df,
        threshold=threshold,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
    )

    trial.set_user_attr("test_trades", test_result["trades"])
    trial.set_user_attr("test_win_rate", test_result["win_rate"])
    trial.set_user_attr("test_profit_factor", test_result["profit_factor"])
    trial.set_user_attr("test_max_drawdown", test_result["max_drawdown"])
    trial.set_user_attr("test_final_return", test_result["final_return"])

    return score


def save_results(study: optuna.Study) -> None:
    os.makedirs("reports", exist_ok=True)

    rows = []

    for trial in study.trials:
        if trial.value is None:
            continue

        row = {
            "trial": trial.number,
            "score": trial.value,
            **trial.params,
            **trial.user_attrs,
        }
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df = results_df.sort_values("score", ascending=False)
    results_df.to_csv(RESULTS_PATH, index=False)

    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        f.write("Best Optuna Trial\n")
        f.write("=================\n\n")
        f.write(f"Best score: {study.best_value}\n\n")

        f.write("Best params:\n")
        for key, value in study.best_params.items():
            f.write(f"{key}: {value}\n")

        f.write("\nValidation metrics:\n")
        for key, value in study.best_trial.user_attrs.items():
            if key.startswith("validation"):
                f.write(f"{key}: {value}\n")

        f.write("\nTest metrics:\n")
        for key, value in study.best_trial.user_attrs.items():
            if key.startswith("test"):
                f.write(f"{key}: {value}\n")

    print(f"\nSaved all Optuna results to: {RESULTS_PATH}")
    print(f"Saved best parameters to: {BEST_PARAMS_PATH}")


def run_optuna_optimizer() -> None:
    print("\n========== Optuna Optimizer ==========")
    print(f"Trials: {N_TRIALS}")
    print(f"Round-trip cost: {2 * (FEE_RATE_PER_SIDE + SLIPPAGE_PER_SIDE):.4%}")
    print("======================================\n")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
    )

    study.enqueue_trial({
        "take_profit_pct": 0.03,
        "stop_loss_pct": 0.015,
        "horizon_candles": 48,
        "probability_threshold": 0.503621,
        "n_estimators": 600,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 30,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
    })

    study.optimize(objective, n_trials=N_TRIALS)

    print("\n========== Best Trial ==========")
    print("Best score:", study.best_value)
    print("Best params:")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    print("\nValidation:")
    for key, value in study.best_trial.user_attrs.items():
        if key.startswith("validation"):
            print(f"{key}: {value}")

    print("\nTest:")
    for key, value in study.best_trial.user_attrs.items():
        if key.startswith("test"):
            print(f"{key}: {value}")

    save_results(study)


if __name__ == "__main__":
    run_optuna_optimizer()