
import os

import numpy as np
import pandas as pd

from ta.momentum import (
    RSIIndicator,
    StochRSIIndicator,
    ROCIndicator,
)
from ta.trend import (
    EMAIndicator,
    SMAIndicator,
    MACD,
    ADXIndicator,
    CCIIndicator,
)
from ta.volatility import (
    AverageTrueRange,
    BollingerBands,
)
from ta.volume import (
    OnBalanceVolumeIndicator,
    MFIIndicator,
)

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    TIMEFRAME,
)


def prepare_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    التحقق من أعمدة البيانات، وترتيبها زمنيًا،
    وحذف التواريخ المكررة قبل حساب المؤشرات.
    """

    required_columns = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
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

    return df


def load_raw_files() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    تحميل بيانات TRB وBTC وETH،
    ثم ترتيبها وتنظيف التواريخ المكررة.
    """

    trb_path = os.path.join(
        RAW_DATA_PATH,
        f"trb_{TIMEFRAME}.csv",
    )

    btc_path = os.path.join(
        RAW_DATA_PATH,
        f"btc_{TIMEFRAME}.csv",
    )

    eth_path = os.path.join(
        RAW_DATA_PATH,
        f"eth_{TIMEFRAME}.csv",
    )

    for path in [trb_path, btc_path, eth_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Raw data file not found: {path}"
            )

    trb = pd.read_csv(
        trb_path,
        parse_dates=["timestamp"],
    )

    btc = pd.read_csv(
        btc_path,
        parse_dates=["timestamp"],
    )

    eth = pd.read_csv(
        eth_path,
        parse_dates=["timestamp"],
    )

    trb = prepare_market_data(trb)
    btc = prepare_market_data(btc)
    eth = prepare_market_data(eth)

    return trb, btc, eth


def add_basic_price_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    إضافة خصائص تغير السعر والعوائد.
    """

    df = df.copy()

    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)
    df["return_6"] = df["close"].pct_change(6)
    df["return_12"] = df["close"].pct_change(12)
    df["return_24"] = df["close"].pct_change(24)

    df["log_return_1"] = np.log(
        df["close"] / df["close"].shift(1)
    )

    df["high_low_range"] = (
        df["high"] - df["low"]
    ) / df["close"]

    df["close_open_range"] = (
        df["close"] - df["open"]
    ) / df["open"]

    return df


def add_volume_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    إضافة متوسطات الحجم ونسب الحجم وVolume Z-Score.
    """

    df = df.copy()

    df["volume_mean_20"] = (
        df["volume"]
        .rolling(20)
        .mean()
    )

    df["volume_mean_50"] = (
        df["volume"]
        .rolling(50)
        .mean()
    )

    df["volume_mean_100"] = (
        df["volume"]
        .rolling(100)
        .mean()
    )

    df["volume_ratio_20"] = (
        df["volume"] / df["volume_mean_20"]
    )

    df["volume_ratio_50"] = (
        df["volume"] / df["volume_mean_50"]
    )

    df["volume_ratio_100"] = (
        df["volume"] / df["volume_mean_100"]
    )

    df["volume_std_50"] = (
        df["volume"]
        .rolling(50)
        .std()
    )

    df["volume_zscore_50"] = (
        df["volume"] - df["volume_mean_50"]
    ) / df["volume_std_50"]

    return df


def add_volatility_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    إضافة خصائص التذبذب ومؤشر ATR.
    """

    df = df.copy()

    df["volatility_12"] = (
        df["return_1"]
        .rolling(12)
        .std()
    )

    df["volatility_24"] = (
        df["return_1"]
        .rolling(24)
        .std()
    )

    df["volatility_48"] = (
        df["return_1"]
        .rolling(48)
        .std()
    )

    atr = AverageTrueRange(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        window=14,
    )

    df["atr_14"] = atr.average_true_range()

    df["atr_pct"] = (
        df["atr_14"] / df["close"]
    )

    return df


def add_technical_indicators(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    إضافة المؤشرات الفنية المستخدمة في البحث والمودل.
    """

    df = df.copy()

    # RSI
    df["rsi_14"] = RSIIndicator(
        close=df["close"],
        window=14,
    ).rsi()

    df["rsi_50"] = RSIIndicator(
        close=df["close"],
        window=50,
    ).rsi()

    # EMA
    df["ema_20"] = EMAIndicator(
        close=df["close"],
        window=20,
    ).ema_indicator()

    df["ema_50"] = EMAIndicator(
        close=df["close"],
        window=50,
    ).ema_indicator()

    df["ema_100"] = EMAIndicator(
        close=df["close"],
        window=100,
    ).ema_indicator()

    df["ema_200"] = EMAIndicator(
        close=df["close"],
        window=200,
    ).ema_indicator()

    # SMA
    df["sma_20"] = SMAIndicator(
        close=df["close"],
        window=20,
    ).sma_indicator()

    df["sma_50"] = SMAIndicator(
        close=df["close"],
        window=50,
    ).sma_indicator()

    df["sma_100"] = SMAIndicator(
        close=df["close"],
        window=100,
    ).sma_indicator()

    # المسافة عن المتوسطات
    df["distance_ema_20"] = (
        df["close"] - df["ema_20"]
    ) / df["ema_20"]

    df["distance_ema_50"] = (
        df["close"] - df["ema_50"]
    ) / df["ema_50"]

    df["distance_ema_200"] = (
        df["close"] - df["ema_200"]
    ) / df["ema_200"]

    # MACD
    macd = MACD(
        close=df["close"],
    )

    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()

    # Bollinger Bands
    bb = BollingerBands(
        close=df["close"],
        window=20,
        window_dev=2,
    )

    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"] = bb.bollinger_lband()

    df["bb_width"] = (
        df["bb_high"] - df["bb_low"]
    ) / df["close"]

    bb_range = (
        df["bb_high"] - df["bb_low"]
    )

    df["bb_position"] = (
        df["close"] - df["bb_low"]
    ) / bb_range.replace(0, np.nan)

    # ADX
    adx = ADXIndicator(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        window=14,
    )

    df["adx_14"] = adx.adx()

    # Stochastic RSI
    stoch_rsi = StochRSIIndicator(
        close=df["close"],
        window=14,
    )

    df["stoch_rsi"] = stoch_rsi.stochrsi()

    # CCI
    cci = CCIIndicator(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        window=20,
    )

    df["cci_20"] = cci.cci()

    # MFI
    mfi = MFIIndicator(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        volume=df["volume"],
        window=14,
    )

    df["mfi_14"] = mfi.money_flow_index()

    # OBV
    obv = OnBalanceVolumeIndicator(
        close=df["close"],
        volume=df["volume"],
    )

    df["obv"] = obv.on_balance_volume()

    # ROC
    roc = ROCIndicator(
        close=df["close"],
        window=12,
    )

    df["roc_12"] = roc.roc()

    return df


def add_structure_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    إضافة خصائص هيكل السوق، القمم، القيعان،
    الاختراقات وسحب السيولة.
    """

    df = df.copy()

    for window in [20, 50, 100, 200]:
        rolling_high = (
            df["high"]
            .rolling(window)
            .max()
        )

        rolling_low = (
            df["low"]
            .rolling(window)
            .min()
        )

        df[f"distance_from_high_{window}"] = (
            df["close"] - rolling_high
        ) / rolling_high

        df[f"distance_from_low_{window}"] = (
            df["close"] - rolling_low
        ) / rolling_low

        df[f"is_near_high_{window}"] = (
            df["close"]
            >= rolling_high * 0.995
        ).astype(int)

        df[f"is_near_low_{window}"] = (
            df["close"]
            <= rolling_low * 1.005
        ).astype(int)

    previous_high_20 = (
        df["high"]
        .shift(1)
        .rolling(20)
        .max()
    )

    previous_low_20 = (
        df["low"]
        .shift(1)
        .rolling(20)
        .min()
    )

    df["liquidity_sweep_high_20"] = (
        (df["high"] > previous_high_20)
        & (df["close"] < df["open"])
    ).astype(int)

    df["liquidity_sweep_low_20"] = (
        (df["low"] < previous_low_20)
        & (df["close"] > df["open"])
    ).astype(int)

    previous_high_50 = (
        df["high"]
        .shift(1)
        .rolling(50)
        .max()
    )

    previous_low_50 = (
        df["low"]
        .shift(1)
        .rolling(50)
        .min()
    )

    df["breakout_high_50"] = (
        df["close"] > previous_high_50
    ).astype(int)

    df["breakdown_low_50"] = (
        df["close"] < previous_low_50
    ).astype(int)

    return df


def add_btc_eth_context(
    trb: pd.DataFrame,
    btc: pd.DataFrame,
    eth: pd.DataFrame,
) -> pd.DataFrame:
    """
    دمج سياق BTC وETH مع بيانات TRB.
    """

    btc_context = btc[
        ["timestamp", "close"]
    ].copy()

    btc_context = btc_context.rename(
        columns={"close": "btc_close"}
    )

    eth_context = eth[
        ["timestamp", "close"]
    ].copy()

    eth_context = eth_context.rename(
        columns={"close": "eth_close"}
    )

    df = trb.merge(
        btc_context,
        on="timestamp",
        how="left",
    )

    df = df.merge(
        eth_context,
        on="timestamp",
        how="left",
    )

    df = (
        df.sort_values("timestamp")
        .reset_index(drop=True)
    )

    # تعبئة القيم من آخر قيمة تاريخية معروفة فقط.
    df["btc_close"] = df["btc_close"].ffill()
    df["eth_close"] = df["eth_close"].ffill()

    df["btc_return_1"] = (
        df["btc_close"].pct_change(1)
    )

    df["btc_return_4"] = (
        df["btc_close"].pct_change(4)
    )

    df["btc_return_24"] = (
        df["btc_close"].pct_change(24)
    )

    df["eth_return_1"] = (
        df["eth_close"].pct_change(1)
    )

    df["eth_return_4"] = (
        df["eth_close"].pct_change(4)
    )

    df["eth_return_24"] = (
        df["eth_close"].pct_change(24)
    )

    df["trb_btc_corr_50"] = (
        df["return_1"]
        .rolling(50)
        .corr(df["btc_return_1"])
    )

    df["trb_eth_corr_50"] = (
        df["return_1"]
        .rolling(50)
        .corr(df["eth_return_1"])
    )

    df["trb_vs_btc_return_24"] = (
        df["return_24"]
        - df["btc_return_24"]
    )

    df["trb_vs_eth_return_24"] = (
        df["return_24"]
        - df["eth_return_24"]
    )

    return df


def build_features() -> pd.DataFrame:
    """
    بناء جميع الخصائص وحفظ ملف features.csv.
    """

    os.makedirs(
        PROCESSED_DATA_PATH,
        exist_ok=True,
    )

    trb, btc, eth = load_raw_files()

    df = trb.copy()

    df = add_basic_price_features(df)
    df = add_volume_features(df)
    df = add_volatility_features(df)
    df = add_technical_indicators(df)
    df = add_structure_features(df)
    df = add_btc_eth_context(
        df,
        btc,
        eth,
    )

    df = (
        df.replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    output_path = os.path.join(
        PROCESSED_DATA_PATH,
        "features.csv",
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"تم حفظ ملف الخصائص: {output_path}"
    )

    print(
        f"عدد الصفوف بعد التنظيف: {len(df)}"
    )

    print(
        f"من: {df['timestamp'].min()}"
    )

    print(
        f"إلى: {df['timestamp'].max()}"
    )

    print(
        f"عدد الخصائص: {len(df.columns)}"
    )

    return df


if __name__ == "__main__":
    build_features()

