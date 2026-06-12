import pandas as pd

from src.config import (
    PROCESSED_DATA_PATH,
    TAKE_PROFIT_PCT,
    STOP_LOSS_PCT,
    HORIZON_CANDLES,
)


def create_trade_label(
    df: pd.DataFrame,
    tp_pct: float,
    sl_pct: float,
    horizon: int,
) -> pd.DataFrame:
    """
    لكل شمعة:
    إذا وصل السعر إلى الهدف +tp قبل وقف الخسارة -sl => label = 1
    إذا وصل إلى وقف الخسارة قبل الهدف => label = 0
    إذا لم يصل لأي منهما خلال horizon => يتم حذفها من التدريب.
    """

    labels = []
    exit_indexes = []
    exit_reasons = []

    for i in range(len(df)):
        entry_price = df.loc[i, "close"]

        take_profit = entry_price * (1 + tp_pct)
        stop_loss = entry_price * (1 - sl_pct)

        label = None
        exit_index = None
        exit_reason = None

        future_data = df.iloc[i + 1:i + 1 + horizon]

        if len(future_data) < horizon:
            labels.append(None)
            exit_indexes.append(None)
            exit_reasons.append(None)
            continue

        for future_index, row in future_data.iterrows():
            hit_tp = row["high"] >= take_profit
            hit_sl = row["low"] <= stop_loss

            if hit_tp and hit_sl:
                # إذا الهدف والوقف ضربوا في نفس الشمعة لا نعرف أيهما أولًا.
                # نختار الاحتمال المحافظ ونعتبرها خسارة.
                label = 0
                exit_index = future_index
                exit_reason = "both_hit_assume_sl"
                break

            if hit_tp:
                label = 1
                exit_index = future_index
                exit_reason = "take_profit"
                break

            if hit_sl:
                label = 0
                exit_index = future_index
                exit_reason = "stop_loss"
                break

        labels.append(label)
        exit_indexes.append(exit_index)
        exit_reasons.append(exit_reason)

    df["label"] = labels
    df["label_exit_index"] = exit_indexes
    df["label_exit_reason"] = exit_reasons

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    return df


def build_labeled_dataset() -> pd.DataFrame:
    features_path = f"{PROCESSED_DATA_PATH}/features.csv"

    df = pd.read_csv(features_path, parse_dates=["timestamp"])

    labeled_df = create_trade_label(
        df=df,
        tp_pct=TAKE_PROFIT_PCT,
        sl_pct=STOP_LOSS_PCT,
        horizon=HORIZON_CANDLES,
    )

    output_path = f"{PROCESSED_DATA_PATH}/labeled_dataset.csv"
    labeled_df.to_csv(output_path, index=False)

    print(f"تم حفظ ملف التدريب: {output_path}")
    print(f"عدد الصفوف بعد Labeling: {len(labeled_df)}")
    print("\nتوزيع النتائج:")
    print(labeled_df["label"].value_counts())

    return labeled_df


if __name__ == "__main__":
    build_labeled_dataset()