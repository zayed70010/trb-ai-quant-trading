# Project basic settings

SYMBOL = "TRB/USDT"
BTC_SYMBOL = "BTC/USDT"
ETH_SYMBOL = "ETH/USDT"

TIMEFRAME = "1h"

# Start date for historical data collection
START_DATE = "2020-01-01T00:00:00Z"

# Data download settings
LIMIT_PER_REQUEST = 1000

# Safety limit only, not the main target
MAX_CANDLES = 70000

# Trade setup
TAKE_PROFIT_PCT = 0.03
STOP_LOSS_PCT = 0.015
HORIZON_CANDLES = 48

# Model settings
TEST_SIZE_RATIO = 0.20
VALID_SIZE_RATIO = 0.20

# Temporary threshold for testing
PROBABILITY_THRESHOLD = 0.503621

# Paths
RAW_DATA_PATH = "data/raw"
PROCESSED_DATA_PATH = "data/processed"
MODEL_PATH = "models/lightgbm_trb_model.pkl"
TRADES_REPORT_PATH = "reports/backtest_trades.csv"

# Trading costs assumptions
FEE_RATE_PER_SIDE = 0.0005       # 0.05% per side
SLIPPAGE_PER_SIDE = 0.0002       # 0.02% per side