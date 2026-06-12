import os

import joblib
import lightgbm as lgb
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    TEST_SIZE_RATIO,
    VALID_SIZE_RATIO,
)


DROP_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "label",
    "label_exit_index",
    "label_exit_reason",
]


def get_feature_columns(df: pd.DataFrame):
    return [col for col in df.columns if col not in DROP_COLUMNS]


def time_split(df: pd.DataFrame):
    df = df.sort_values("timestamp").reset_index(drop=True)

    n = len(df)

    test_size = int(n * TEST_SIZE_RATIO)
    valid_size = int(n * VALID_SIZE_RATIO)

    train_end = n - test_size - valid_size
    valid_end = n - test_size

    train_df = df.iloc[:train_end]
    valid_df = df.iloc[train_end:valid_end]
    test_df = df.iloc[valid_end:]

    return train_df, valid_df, test_df


def print_metrics(name, y_true, y_pred, y_proba):
    print(f"\n========== {name} Results ==========")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1:", f1_score(y_true, y_pred, zero_division=0))

    try:
        print("ROC AUC:", roc_auc_score(y_true, y_proba))
    except ValueError:
        print("ROC AUC: cannot be calculated because only one class is present.")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))


def train_lightgbm():
    df = pd.read_csv(
        f"{PROCESSED_DATA_PATH}/labeled_dataset.csv",
        parse_dates=["timestamp"],
    )

    train_df, valid_df, test_df = time_split(df)

    feature_cols = get_feature_columns(df)

    X_train = train_df[feature_cols]
    y_train = train_df["label"]

    X_valid = valid_df[feature_cols]
    y_valid = valid_df["label"]

    X_test = test_df[feature_cols]
    y_test = test_df["label"]

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        class_weight="balanced",
        force_col_wise=True,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=50),
        ],
    )

    valid_proba = model.predict_proba(X_valid)[:, 1]
    valid_pred = (valid_proba >= 0.5).astype(int)

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)

    print_metrics("Validation", y_valid, valid_pred, valid_proba)
    print_metrics("Test", y_test, test_pred, test_proba)

    os.makedirs("models", exist_ok=True)

    model_package = {
        "model": model,
        "feature_columns": feature_cols,
    }

    joblib.dump(model_package, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    valid_output = valid_df.copy()
    valid_output["probability"] = valid_proba
    valid_output["prediction"] = valid_pred

    valid_output_path = f"{PROCESSED_DATA_PATH}/validation_predictions.csv"
    valid_output.to_csv(valid_output_path, index=False)
    print(f"Validation predictions saved to: {valid_output_path}")

    test_output = test_df.copy()
    test_output["probability"] = test_proba
    test_output["prediction"] = test_pred

    test_output_path = f"{PROCESSED_DATA_PATH}/test_predictions.csv"
    test_output.to_csv(test_output_path, index=False)
    print(f"Test predictions saved to: {test_output_path}")

    return model, test_output


if __name__ == "__main__":
    train_lightgbm()