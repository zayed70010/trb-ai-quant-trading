# TRB AI Quant Trading System

## Project Overview

This project is a research-based AI Quant Trading System focused on the cryptocurrency pair:

```text
TRB/USDT
```

The goal is not to predict the final future price directly. Instead, the model predicts the probability that a specific trade setup will succeed.

The main prediction question is:

```text
After the current candle closes, will TRB/USDT reach the take-profit level before hitting the stop-loss level within a fixed number of future candles?
```

This transforms the trading problem into a binary classification problem.

Example:

```text
Entry: close price of the current candle
Take Profit: +3%
Stop Loss: -1.5%
Horizon: 48 candles
Timeframe: 1h
```

If the price reaches the take-profit level before the stop-loss level:

```text
label = 1
```

If the price reaches the stop-loss level before the take-profit level:

```text
label = 0
```

If both TP and SL are hit in the same candle, the conservative assumption is used:

```text
label = 0
```

---

## Important Disclaimer

This project is for research and educational purposes only.

It is not financial advice and must not be used for real-money trading without further validation, paper trading, risk management, and live forward testing.

The current model is still in the research stage and is not production-ready.

---

## Current Project Status

The project currently supports:

```text
Historical data collection
Feature engineering
Trade labeling
LightGBM model training
Backtesting
Threshold optimization
Parameter sweep
Trading cost simulation
Trade analysis
Equity curve generation
```

The project is currently in:

```text
Research MVP stage
```

It is not yet a live trading bot.

---

## Current Target Asset

The main trading asset is:

```text
TRB/USDT
```

The following assets are used only as market context features:

```text
BTC/USDT
ETH/USDT
```

BTC and ETH are not traded by the current version. They are used to help the model understand broader market movement.

---

## Current Timeframe

The current timeframe is:

```text
1h
```

This means every candle represents one hour.

For example:

```text
HORIZON_CANDLES = 48
```

means the model checks whether TP or SL is reached within the next 48 hours.

---

## Current Best Candidate Setup

After running parameter sweep with trading costs included, the best candidate setup found so far is:

```text
Take Profit: +3%
Stop Loss: -1.5%
Horizon: 48 candles
Threshold: 0.503621
Timeframe: 1h
```

This setup means:

```text
After a 1h candle closes, if the model probability is greater than or equal to 0.503621, a BUY signal is generated.
The trade target is +3%.
The stop loss is -1.5%.
The maximum holding window is 48 hours.
```

In the cost-adjusted parameter sweep, this setup produced approximately:

```text
Test Trades: 100
Test Win Rate: 41%
Test Profit Factor: 1.212
Test Max Drawdown: -23.85%
Test Final Return: +19.78%
```

However, this result is not enough to consider the system production-ready because:

```text
The number of trades is relatively small.
The validation result was weaker than the test result.
The strategy may be overfit to a specific market regime.
More walk-forward testing is required.
```

---

## Trading Cost Assumptions

The project currently uses the following cost assumptions:

```python
FEE_RATE_PER_SIDE = 0.0005
SLIPPAGE_PER_SIDE = 0.0002
```

This means:

```text
Fee per side: 0.05%
Slippage per side: 0.02%
Round-trip cost: 0.14%
```

Round-trip cost means entry cost plus exit cost.

---

## Project Structure

```text
trading/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_collector.py
│   ├── feature_engineering.py
│   ├── labeling.py
│   ├── train_model.py
│   ├── backtest.py
│   ├── evaluate.py
│   ├── threshold_optimizer.py
│   ├── threshold_validator.py
│   ├── parameter_sweep.py
│   └── analyze_trades.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## File Descriptions

### `src/config.py`

Contains all project settings:

```text
Symbols
Timeframe
Start date
TP / SL / horizon
Probability threshold
Trading costs
File paths
```

Important variables:

```python
SYMBOL = "TRB/USDT"
BTC_SYMBOL = "BTC/USDT"
ETH_SYMBOL = "ETH/USDT"

TIMEFRAME = "1h"
START_DATE = "2020-01-01T00:00:00Z"

TAKE_PROFIT_PCT = 0.03
STOP_LOSS_PCT = 0.015
HORIZON_CANDLES = 48
PROBABILITY_THRESHOLD = 0.503621

FEE_RATE_PER_SIDE = 0.0005
SLIPPAGE_PER_SIDE = 0.0002
```

---

### `src/data_collector.py`

Downloads OHLCV historical data from Binance using `ccxt`.

It downloads data for:

```text
TRB/USDT
BTC/USDT
ETH/USDT
```

The data is saved to:

```text
data/raw/trb_1h.csv
data/raw/btc_1h.csv
data/raw/eth_1h.csv
```

The system currently downloads data from the configured `START_DATE` until the latest available candle.

---

### `src/feature_engineering.py`

Builds features from raw OHLCV data.

Feature categories include:

```text
Price returns
Log returns
Volume ratios
Volume z-score
Volatility
ATR
RSI
EMA
SMA
MACD
Bollinger Bands
ADX
Stochastic RSI
CCI
MFI
OBV
ROC
Distance from rolling highs and lows
Liquidity sweep features
Breakout and breakdown features
BTC and ETH market context
Correlation with BTC and ETH
Relative performance versus BTC and ETH
```

The output file is saved as:

```text
data/processed/features.csv
```

---

### `src/labeling.py`

Creates the binary trade labels.

For each candle, the system checks future candles and determines whether TP or SL is hit first.

If TP is hit first:

```text
label = 1
```

If SL is hit first:

```text
label = 0
```

If both are hit in the same candle:

```text
label = 0
```

The output file is saved as:

```text
data/processed/labeled_dataset.csv
```

---

### `src/train_model.py`

Trains a LightGBM binary classification model.

The data is split chronologically into:

```text
Train
Validation
Test
```

No random shuffle is used, because this is time-series trading data.

The model is saved to:

```text
models/lightgbm_trb_model.pkl
```

The predictions are saved to:

```text
data/processed/validation_predictions.csv
data/processed/test_predictions.csv
```

Current model:

```text
LightGBM Classifier
```

Reason for using LightGBM:

```text
Fast training
Works well with tabular features
Easy to update
Better practical starting point than LSTM or Transformer for this dataset
```

---

### `src/backtest.py`

Runs a backtest on the test predictions.

A trade is opened when:

```text
probability >= PROBABILITY_THRESHOLD
```

It calculates:

```text
Entry
Take profit
Stop loss
Gross PnL
Trading costs
Net PnL
Equity curve
Cumulative return
```

The trades report is saved to:

```text
reports/backtest_trades.csv
```

Trading costs are included:

```text
Fees
Slippage
```

---

### `src/evaluate.py`

Evaluates the generated trades.

Metrics include:

```text
Total trades
Wins
Losses
Win rate
Average win
Average loss
Profit factor
Expectancy
Maximum drawdown
Sharpe ratio approximation
Max win streak
Max loss streak
Last 50 win rate
Last 200 win rate
Final return
```

---

### `src/threshold_optimizer.py`

Tests different probability thresholds on the test predictions.

This file was useful in early testing, but it can overfit because it selects the best threshold directly from the test data.

It should be used only for exploration.

---

### `src/threshold_validator.py`

A more reliable threshold validation approach.

It:

```text
1. Finds the best threshold on validation data.
2. Applies the selected threshold to test data.
3. Reports whether the selected threshold generalizes.
```

This is better than choosing the best threshold directly on test data.

---

### `src/parameter_sweep.py`

Runs multiple experiments across different trade setups.

It tests combinations of:

```text
Take Profit
Stop Loss
Horizon
Threshold
```

Current sweep values:

```python
tp_values = [0.01, 0.015, 0.02, 0.03]
sl_values = [0.005, 0.0075, 0.01, 0.015]
horizon_values = [12, 24, 48]
```

The sweep trains a new model for each TP/SL/Horizon setup.

It selects the best threshold on validation data, then evaluates the selected threshold on test data.

The current version includes:

```text
Fees
Slippage
Net PnL
```

The output file is saved to:

```text
reports/parameter_sweep_results_with_costs.csv
```

---

### `src/analyze_trades.py`

Analyzes the final backtest trades.

It produces:

```text
Trade summary
Recent trades performance
Yearly performance
Monthly performance
Equity curve
```

Output files:

```text
reports/analyzed_trades.csv
reports/yearly_performance.csv
reports/monthly_performance.csv
reports/equity_curve.png
```

---

### `main.py`

Runs the full pipeline:

```text
1. Download market data
2. Build features
3. Build labels
4. Train model
5. Run backtest
6. Evaluate results
```

Run it with:

```powershell
python main.py
```

---

## Installation

Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\activate
```

Install requirements:

```powershell
pip install -r requirements.txt
```

---

## Requirements

The project currently uses:

```text
pandas
numpy
ccxt
scikit-learn
lightgbm
ta
matplotlib
joblib
```

Example `requirements.txt`:

```text
pandas
numpy
ccxt
scikit-learn
lightgbm
ta
matplotlib
joblib
```

---

## How to Run the Full Pipeline

```powershell
python main.py
```

---

## How to Run Parameter Sweep

```powershell
python -m src.parameter_sweep
```

The parameter sweep with costs saves results to:

```text
reports/parameter_sweep_results_with_costs.csv
```

---

## How to Analyze Trades

```powershell
python -m src.analyze_trades
```

This creates:

```text
reports/equity_curve.png
reports/analyzed_trades.csv
reports/yearly_performance.csv
reports/monthly_performance.csv
```

---

## Current Research Findings

### Early setups failed after validation

The initial setups such as:

```text
TP = +1%
SL = -0.5%
Horizon = 24
```

and:

```text
TP = +1.5%
SL = -0.75%
Horizon = 24
```

looked promising on validation but failed on test.

This showed that the model was overfitting to validation periods.

---

### Costs changed the results significantly

Before fees and slippage, some setups looked profitable.

After adding round-trip cost of approximately:

```text
0.14%
```

most setups became unprofitable.

This proves that trading costs are very important, especially when stop loss and take profit levels are small.

---

### Current best candidate after costs

Best candidate after costs:

```text
TP = +3%
SL = -1.5%
Horizon = 48
Threshold = 0.503621
```

Result:

```text
Test Profit Factor: about 1.212
Test Final Return: about +19.78%
Test Trades: 100
Test Max Drawdown: about -23.85%
```

This is promising but not enough for production.

---

## Known Weaknesses

Current weaknesses:

```text
Model ROC AUC is close to random.
Results may depend on specific market regimes.
The number of trades for the best setup is small.
Validation performance is not always consistent with test performance.
No walk-forward retraining yet.
No funding rate data yet.
No open interest data yet.
No liquidation data yet.
No order book imbalance data yet.
No Telegram alert system yet.
No live trading engine yet.
No TradingView integration yet.
```

---

## Next Development Steps

Recommended next steps:

```text
1. Fix config to use TP=3%, SL=1.5%, Horizon=48, Threshold=0.503621.
2. Run main.py.
3. Run analyze_trades.py.
4. Inspect equity_curve.png.
5. Check if the profit is distributed across time or concentrated in a short period.
6. Add walk-forward validation.
7. Add feature importance analysis.
8. Test CatBoost and XGBoost.
9. Add funding rate and open interest.
10. Add market regime filters.
11. Only after stronger validation, build Telegram alerts and live signal mode.
```

---

## Suggested Prompt for Future AI Assistant

Use this prompt if continuing the project with another AI assistant:

```text
I am working on a Python AI Quant Trading System for TRB/USDT.

The project is located in a folder named trading.

The current structure is:

src/config.py
src/data_collector.py
src/feature_engineering.py
src/labeling.py
src/train_model.py
src/backtest.py
src/evaluate.py
src/threshold_optimizer.py
src/threshold_validator.py
src/parameter_sweep.py
src/analyze_trades.py
main.py
requirements.txt

The system uses 1h candles.
The main traded symbol is TRB/USDT.
BTC/USDT and ETH/USDT are used only as market context features.

The current best candidate setup after fees and slippage is:
TP = 0.03
SL = 0.015
Horizon = 48
Threshold = 0.503621

Trading cost assumptions:
FEE_RATE_PER_SIDE = 0.0005
SLIPPAGE_PER_SIDE = 0.0002

The model is LightGBM.
The system creates labels based on whether TP or SL is hit first within the horizon.
The project has already implemented:
historical data download, feature engineering, labeling, training, backtesting, evaluation, threshold validation, parameter sweep with costs, and trade analysis.

Do not start from scratch.
Continue from the existing architecture and file names.
The next priority is:
1. Analyze the current best setup.
2. Add walk-forward validation.
3. Add feature importance.
4. Add CatBoost and XGBoost comparison.
5. Add funding rate and open interest features.
6. Improve robustness before building Telegram or TradingView integration.
```

---

## GitHub Notes

Do not commit generated files such as:

```text
venv/
.venv/
data/raw/
data/processed/
models/
reports/*.csv
reports/*.png
```

Only commit source code and documentation.

Recommended `.gitignore`:

```gitignore
venv/
.venv/
__pycache__/
*.pyc

data/raw/
data/processed/

models/
reports/*.csv
reports/*.png

.env
.DS_Store
.vscode/
```
## Latest Project Update: Liquidity Sweep Strategy Research

This update documents the latest research phase added to the TRB AI Quant Trading System.

The project is no longer only a basic machine learning backtest.
It now includes a rule-based research layer designed to discover, test, and validate high-probability crypto trading setups before integrating them into the main trading model.

The main idea of this update was to search for a stronger entry condition instead of relying only on model predictions or random indicator signals.

---

## What Was Added

The following new research files were added:

```text
src/indicator_research.py
src/target_matrix_research.py
src/base_filter_research.py
src/rule_time_report.py
src/rule_robustness_test.py
```

New research reports were also generated inside the `reports/` folder.

---

## Research Goal

The goal of this phase was not to create many trades every day.

The goal was to find a higher-quality entry rule that can wait for strong conditions, even if it only gives a trade every few days or less.

The strategy focuses on short-term rebound opportunities after liquidity sweeps.

Current main test setup:

```text
Take Profit: 1.0%
Stop Loss: 1.5%
Horizon: 72 candles
Round-trip trading cost: approximately 0.14%
```

The trading cost includes estimated fees and slippage.

---

## Strategy Idea Discovered

The strongest discovered idea is based on this market behavior:

```text
Price sweeps liquidity below a recent low
+ MACD starts turning bullish
+ MFI shows the market was under pressure
+ price is still low inside the Bollinger Band range
= possible short-term rebound setup
```

In simple form:

```text
Liquidity Sweep Low
+ Bullish MACD
+ Low MFI
+ Low Bollinger Band Position
= Potential short-term bounce
```

---

## Main Rules Tested

### 1. Strict Rule

```text
strict_macd_sweep_mfi_bb
```

Condition:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40
AND BB Position < 0.35
```

This rule gives fewer trades, but the quality is higher.

Robustness summary:

```text
Tested setups: 27
Profitable setups: 27
Average win rate: 87.22%
Average profit factor: 3.850
Average final return: 11.52%
Average trades: 20
Profitable ratio: 100%
```

---

### 2. Balanced Rule

```text
balanced_macd_sweep_mfi
```

Condition:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40
```

This rule is less strict, so it gives more trades.

Robustness summary:

```text
Tested setups: 27
Profitable setups: 27
Average win rate: 73.48%
Average profit factor: 1.485
Average final return: 6.44%
Average trades: 31
Profitable ratio: 100%
```

---

### 3. Volume-Safe Rule

```text
volume_safe_macd_sweep_bb
```

Condition:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND BB Position < 0.35
AND volume_zscore_50 <= 1.0
```

This rule tries to avoid abnormal volume spikes.

Robustness summary:

```text
Tested setups: 27
Profitable setups: 26
Average win rate: 72.74%
Average profit factor: 1.432
Average final return: 5.73%
Average trades: 30.41
Profitable ratio: 96.30%
```

---

## Robustness Test

A robustness test was added to make sure the strategy does not only work on one exact TP/SL/Horizon setting.

The following values were tested:

```text
Take Profit: 0.8%, 1.0%, 1.2%
Stop Loss: 1.2%, 1.5%, 1.8%
Horizon: 48, 72, 96
```

This produced 27 tested setups for each rule.

The result showed that the discovered rules stayed profitable across different target, stop loss, and horizon settings.

This is important because it reduces the chance that the rule is only overfitted to one exact parameter combination.

---

## Time Distribution Test

A time report was also added to check whether the winning trades appeared only in one short period or across multiple years.

The discovered rules produced trades across different years from 2020 to 2026.

This is a positive sign because the pattern was not limited to one isolated month.

However, the number of trades is still limited, so more validation is required before using the strategy in live trading.

---

## Current Status

The project currently has one promising rule-based strategy family:

```text
Liquidity Sweep Reversal Strategy
```

The current strategy is promising, but it is still a research result.

It should not be considered ready for live trading yet.

The next major step is to test it using out-of-sample and walk-forward validation.

---

## Important Notes

The current strategy is not designed to open a trade every day.

It is designed to wait for stronger setups.

That means the system may produce fewer trades, but each trade should have better conditions.

The current research direction is:

```text
Quality of entries first
Number of trades second
```

---

## Next Steps

The next planned steps are:

1. Add walk-forward testing.
2. Split the data into research and future test periods.
3. Test the discovered rules year by year.
4. Add the best rule into the main backtesting engine.
5. Add real position management.
6. Prevent repeated buy signals while already in a trade.
7. Add BUY / HOLD / SELL logic.
8. Compare rule-based entries with machine learning model entries.
9. Use the rule as a filter or feature for the ML model.
10. Build a combined ML + rule-based strategy.

---

## Future Roadmap

Future improvements planned for this project:

### 1. Test More Strategy Families

The current project tested mainly a liquidity sweep reversal idea.

Future versions should test more crypto strategy types, such as:

```text
Trend Following
Breakout Trading
Mean Reversion
Advanced Liquidity Sweep Strategies
Volume Spike Strategies
Volatility Expansion Strategies
Pullback Continuation Strategies
BTC/ETH Market Regime Filters
Multi-Timeframe Confirmation
Funding Rate Strategies
Order Book Strategies
News and Sentiment Strategies
On-chain Data Strategies
```

The plan is to test these strategies one by one and add only the strategies that pass robustness and out-of-sample testing.

---

### 2. Test More Charts and Assets

The current research is focused on TRB.

Future research should test the same system on more crypto assets, such as:

```text
BTC
ETH
SOL
BNB
XRP
DOGE
LINK
AVAX
Other high-volume altcoins
```

The goal is to understand whether the discovered logic works only on TRB or can be generalized to other crypto markets.

---

### 3. Multi-Timeframe Analysis

The current system mainly works on one timeframe.

Future improvements should test multi-timeframe confirmation, for example:

```text
1H entry with 4H trend confirmation
1H entry with daily market regime
Avoid long entries during strong higher-timeframe downtrends
Only enter when short-term reversal agrees with larger market structure
```

---

### 4. Position Management

The current research focuses mainly on entry quality.

Future versions should include a complete position management system:

```text
FLAT → BUY → HOLD → SELL
```

The system should not keep opening new buy trades while already inside a trade.

Future exit methods to test:

```text
Fixed TP/SL
Trailing stop
Time-based exit
Indicator-based exit
ML-based exit probability
Partial take profit
```

---

### 5. Walk-Forward Testing

The next major validation step is walk-forward testing.

Example structure:

```text
Research period: 2020–2022
Validation period: 2023
Test period: 2024
Forward test period: 2025–2026
```

The goal is to verify that the strategy still works on future data after being discovered on past data.

---

### 6. Strategy Ranking Engine

Future versions should include a system that compares strategies using:

```text
Win rate
Profit factor
Expectancy
Max drawdown
Final return
Number of trades
Stability by year
Robustness across TP/SL/Horizon
Out-of-sample performance
```

The system should not choose a strategy only because it has the highest win rate.

It should prefer strategies that are stable, realistic, and survive multiple tests.

---

### 7. Machine Learning Integration

After testing rule-based strategies, the best rules can be integrated into the machine learning pipeline.

Possible integration methods:

```text
Add rule signals as model features
Use rule confirmation as an entry filter
Train the model only on high-quality rule candidates
Use ML to rank rule-based signals
Use ML to decide whether to take or skip a rule-based trade
```

---

### 8. Risk Management

Future versions should include stronger risk management:

```text
Fixed risk per trade
Maximum daily loss
Maximum weekly loss
Stop trading after loss streak
Position sizing based on volatility
Maximum open positions
Capital protection rules
```

---

### 9. Reporting Improvements

Future reports should include:

```text
Equity curve charts
Monthly performance tables
Yearly performance tables
Trade distribution charts
Best and worst trades
Entry condition explanations
Strategy comparison dashboard
Out-of-sample comparison
```

---

## Final Note

The current results are promising, but they are still historical research results.

They should not be treated as guaranteed live trading performance.

The next important step is out-of-sample validation and walk-forward testing before considering any live or paper trading usage.
