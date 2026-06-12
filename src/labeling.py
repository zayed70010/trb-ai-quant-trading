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
    إنشاء نتيجة افتراضية لكل شمعة:

    label = 1:
        وصل السعر إلى هدف الربح قبل وقف الخسارة.

    label = 0:
        وصل السعر إلى وقف الخسارة قبل هدف الربح.

    إذا وصل الهدف والوقف داخل الشمعة نفسها:
        نفترض السيناريو المحافظ ونعتبرها خسارة.

    إذا لم يصل السعر إلى الهدف أو الوقف خلال horizon:
        يتم استبعاد الصف من بيانات التصنيف الحالية.

    entry_bar_index وlabel_exit_index يستخدمان أرقام الشموع
    الأصلية قبل حذف أي صفوف، لتجنب أخطاء تداخل الصفقات.
    """

    required_columns = {"timestamp", "close", "high", "low"}

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if tp_pct <= 0:
        raise ValueError("tp_pct must be greater than zero.")

    if sl_pct <= 0:
        raise ValueError("sl_pct must be greater than zero.")

    if horizon <= 0:
        raise ValueError("horizon must be greater than zero.")

    # ترتيب البيانات زمنيًا وإنشاء RangeIndex ثابت.
    df = (
        df.sort_values("timestamp")
        .reset_index(drop=True)
        .copy()
    )

    # رقم الشمعة الأصلي الذي لا يتغير بعد حذف الصفوف.
    df["entry_bar_index"] = df.index.astype(int)

    labels = []
    exit_indexes = []
    exit_bars_list = []
    exit_reasons = []

    total_rows = len(df)

    for entry_index in range(total_rows):
        entry_price = float(df.iloc[entry_index]["close"])

        take_profit = entry_price * (1 + tp_pct)
        stop_loss = entry_price * (1 - sl_pct)

        label = None
        exit_index = None
        exit_bars = None
        exit_reason = None

        future_start = entry_index + 1
        future_end = future_start + horizon

        # لا نستخدم آخر الصفوف إذا لم يتوفر لها Horizon كامل.
        if future_end > total_rows:
            labels.append(None)
            exit_indexes.append(None)
            exit_bars_list.append(None)
            exit_reasons.append("insufficient_future_data")
            continue

        for future_position in range(future_start, future_end):
            row = df.iloc[future_position]

            hit_tp = float(row["high"]) >= take_profit
            hit_sl = float(row["low"]) <= stop_loss

            if hit_tp and hit_sl:
                # لا نعرف أيهما حدث أولًا داخل الشمعة.
                # نستخدم التقدير المحافظ ونعتبرها خسارة.
                label = 0
                exit_index = future_position
                exit_bars = future_position - entry_index
                exit_reason = "both_hit_assume_sl"
                break

            if hit_tp:
                label = 1
                exit_index = future_position
                exit_bars = future_position - entry_index
                exit_reason = "take_profit"
                break

            if hit_sl:
                label = 0
                exit_index = future_position
                exit_bars = future_position - entry_index
                exit_reason = "stop_loss"
                break

        if label is None:
            exit_reason = "timeout_no_barrier_hit"

        labels.append(label)
        exit_indexes.append(exit_index)
        exit_bars_list.append(exit_bars)
        exit_reasons.append(exit_reason)

    df["label"] = labels
    df["label_exit_index"] = exit_indexes
    df["label_exit_bars"] = exit_bars_list
    df["label_exit_reason"] = exit_reasons

    # مؤقتًا نحذف حالات timeout للمحافظة على توافق التدريب الحالي.
    labeled_df = df.dropna(
        subset=["label", "label_exit_index", "label_exit_bars"]
    ).copy()

    labeled_df["label"] = labeled_df["label"].astype(int)
    labeled_df["entry_bar_index"] = (
        labeled_df["entry_bar_index"].astype(int)
    )
    labeled_df["label_exit_index"] = (
        labeled_df["label_exit_index"].astype(int)
    )
    labeled_df["label_exit_bars"] = (
        labeled_df["label_exit_bars"].astype(int)
    )

    return labeled_df


def build_labeled_dataset() -> pd.DataFrame:
    features_path = f"{PROCESSED_DATA_PATH}/features.csv"

    df = pd.read_csv(
        features_path,
        parse_dates=["timestamp"],
    )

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

    print("\nأسباب الخروج:")
    print(labeled_df["label_exit_reason"].value_counts())

    return labeled_df


if __name__ == "__main__":
    build_labeled_dataset()