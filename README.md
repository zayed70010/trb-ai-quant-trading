# TRB AI Quant Trading Research System

## Project Overview

This project is a modular AI and quantitative trading research system currently focused on:

```text
TRB/USDT
```

The project started as a LightGBM machine learning model that predicts whether a trade will reach its take-profit level before its stop-loss level.

It has now expanded into a broader crypto strategy research environment that can:

```text
Collect historical market data
Build technical and market-context features
Create trade labels
Train machine learning models
Backtest model predictions
Research rule-based strategies
Test technical indicator combinations
Test TP / SL / Horizon combinations
Evaluate trading costs
Prevent overlapping positions
Validate strategies across different years
Test realistic next-candle execution
Generate detailed performance reports
```

The project is still a research system.

It is not yet a production-ready or live trading bot.

---

## Important Disclaimer

This project is for research and educational purposes only.

It is not financial advice.

The historical results in this repository do not guarantee future profitability.

The system must complete additional validation, execution stress testing, paper trading, risk management, and live forward testing before any real-money use is considered.

---

# Full Project Vision

The final objective is not to build a bot based on one indicator, one rule, one coin, or one machine learning model.

The long-term objective is to build a complete crypto research and trading system that can:

```text
Study historical charts
Test technical indicators
Test complete trading strategies
Test chart structures and market patterns
Test multiple coins
Test multiple timeframes
Test multiple market conditions
Compare all strategy results
Reject unstable strategies
Gradually combine only validated strategies
Use machine learning to rank the best opportunities
Manage positions using BUY / HOLD / SELL
```

The system should eventually study each strategy separately before integrating it with other strategies.

The development process should follow this logic:

```text
Create strategy
→ Backtest strategy
→ Include fees and slippage
→ Run robustness tests
→ Run execution stress tests
→ Run time-based validation
→ Run paper trading
→ Keep or reject the strategy
→ Combine validated strategies gradually
```

---

## Main Performance Objective

The first objective is to achieve the highest realistic and stable success rate possible.

The project should not select a strategy only because it has a high historical win rate.

A strategy must also have:

```text
Positive expectancy
Profit Factor above 1
Acceptable drawdown
Enough trades
Stable yearly performance
Robustness across nearby settings
Realistic execution assumptions
Good performance on unseen future data
```

The preferred future target is to discover high-confidence strategies that may achieve a success rate around:

```text
70% to 90%
```

However, the project does not assume that 90% is always possible.

The system should search for the highest stable win rate supported by real evidence, without manipulating the rules or reducing the number of trades until the result becomes misleading.

---

## Desired Future Trade Frequency

The long-term desired trade frequency is approximately:

```text
One qualified trade every 1 to 3 days
```

This target should not be reached by weakening a strong strategy.

It should be reached by combining:

```text
Multiple validated strategies
Multiple crypto assets
Multiple timeframes
Different market regimes
```

For example, one strict strategy may only produce a few trades per year on TRB.

However, the combination of several validated strategies across BTC, ETH, SOL, TRB, and other liquid assets may produce qualified opportunities more frequently.

The final principle is:

```text
Do not sacrifice trade quality only to increase trade frequency.
Increase frequency through diversification.
```

---

# Current Development Status

The project currently contains two main research components:

```text
1. Machine Learning Trading Pipeline
2. Rule-Based Strategy Research Pipeline
```

The current development stage is:

```text
Advanced Research MVP
```

The project is not yet:

```text
A live trading bot
A Telegram signal bot
A TradingView strategy
An exchange execution system
A production portfolio manager
```

---

# Current Market Data

## Main Traded Asset

```text
TRB/USDT
```

## Market Context Assets

```text
BTC/USDT
ETH/USDT
```

BTC and ETH are currently used as contextual features.

They are not traded by the current version.

## Current Timeframe

```text
1 hour
```

## Current Processed Dataset

```text
Rows: 50,489
Start: 2020-09-06 14:00:00
End: 2026-06-12 02:00:00
Features: 84
```

---

# Trading Cost Assumptions

The current default assumptions are:

```python
FEE_RATE_PER_SIDE = 0.0005
SLIPPAGE_PER_SIDE = 0.0002
```

This represents:

```text
Fee per side: 0.05%
Slippage per side: 0.02%
Estimated round-trip cost: 0.14%
```

Round-trip cost includes entry and exit.

---

# Current Project Structure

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
│   ├── analyze_trades.py
│   ├── threshold_optimizer.py
│   ├── threshold_validator.py
│   ├── parameter_sweep.py
│   ├── optuna_optimizer.py
│   ├── indicator_research.py
│   ├── target_matrix_research.py
│   ├── base_filter_research.py
│   ├── rule_time_report.py
│   ├── rule_robustness_test.py
│   └── walk_forward_rule_test.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Core File Descriptions

## `src/config.py`

Contains the main project configuration:

```text
Symbols
Timeframe
Start date
TP / SL / Horizon
Probability threshold
Trading costs
Data paths
Model paths
Report paths
```

---

## `src/data_collector.py`

Downloads historical OHLCV data using `ccxt`.

Current assets:

```text
TRB/USDT
BTC/USDT
ETH/USDT
```

The raw data is saved inside:

```text
data/raw/
```

---

## `src/feature_engineering.py`

Builds the processed market features.

Current feature groups include:

```text
Price returns
Log returns
Candle ranges
Volume moving averages
Volume ratios
Volume Z-Score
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
Distance from rolling highs
Distance from rolling lows
Near-high and near-low flags
Liquidity sweep features
Breakout and breakdown features
BTC context
ETH context
BTC and ETH correlations
Relative performance against BTC and ETH
```

The output is saved to:

```text
data/processed/features.csv
```

### Latest Feature Engineering Improvements

The feature engineering pipeline was updated to:

```text
Sort market data chronologically
Remove duplicated timestamps
Validate required OHLCV columns
Prevent disordered rolling calculations
Replace infinite values
Drop invalid rows
Rebuild the final processed dataset safely
```

The reviewed current features do not show an obvious future-data leak.

Important strategy features such as:

```text
MACD
MFI
Bollinger Bands
Volume Z-Score
Liquidity Sweep Low
```

use only current and historical candle information.

---

## `src/labeling.py`

Creates trade labels by checking whether TP or SL is reached first.

Current label logic:

```text
TP first → label = 1
SL first → label = 0
TP and SL in the same candle → conservative loss
No barrier within Horizon → excluded from current ML classification dataset
```

### Important Indexing Fix

A previous version mixed:

```text
Original candle indexes
and
new row indexes after dropping unlabeled rows
```

This could produce inaccurate calculations for:

```text
Trade overlap
Exit position
Holding duration
Average exit bars
Strategy reports
```

The labeling system now stores:

```text
entry_bar_index
label_exit_index
label_exit_bars
label_exit_reason
```

These values use the original candle positions.

The research scripts were also updated to use these corrected values.

---

## `src/train_model.py`

Trains a LightGBM binary classification model.

The dataset is divided chronologically into:

```text
Training
Validation
Testing
```

No random shuffle is used because this is time-series data.

The model predicts the probability that TP will be reached before SL.

---

## `src/backtest.py`

Runs a backtest using the machine learning predictions.

It currently calculates:

```text
Entry
TP
SL
Gross PnL
Trading fees
Slippage
Net PnL
Equity
Cumulative return
```

The historical ML backtest report is saved to:

```text
reports/backtest_trades.csv
```

---

## `src/evaluate.py`

Calculates:

```text
Total trades
Wins
Losses
Win rate
Average win
Average loss
Profit Factor
Expectancy
Maximum drawdown
Sharpe approximation
Maximum win streak
Maximum loss streak
Recent win rate
Final return
```

---

## `src/indicator_research.py`

Tests:

```text
Individual technical conditions
Two-condition combinations
No-overlap trade simulation
Indicator performance after costs
```

The first major conclusion was that individual indicators were not enough.

The strongest early idea appeared when combining:

```text
Bullish MACD
with
Liquidity Sweep Low
```

---

## `src/target_matrix_research.py`

Tests different combinations of:

```text
Take Profit
Stop Loss
Horizon
```

The purpose is to understand which trade target structure is suitable for TRB volatility.

Very tight stop losses performed poorly.

The main rule-research setup became:

```text
TP: 1.00%
SL: 1.50%
Horizon: 72 candles
```

---

## `src/base_filter_research.py`

Tests additional filters around the main strategy idea:

```text
Bullish MACD
+
Liquidity Sweep Low
```

Additional filters include:

```text
MFI
Bollinger position
ADX
Volume Z-Score
BTC direction
ETH direction
Relative performance
Trend filters
Avoid filters
```

This research discovered the three current rule candidates.

---

## `src/rule_time_report.py`

Checks whether the strategy results are concentrated in one short period.

The current rules generated trades across multiple years between:

```text
2020 and 2026
```

This is better than finding all winning trades in one isolated market period.

However, the number of trades remains small.

---

## `src/rule_robustness_test.py`

Tests whether each rule remains profitable across nearby trade settings.

Test matrix:

```text
TP:
0.8%
1.0%
1.2%

SL:
1.2%
1.5%
1.8%

Horizon:
48
72
96
```

Each rule was tested on:

```text
27 parameter combinations
```

Corrected stability results:

```text
strict_macd_sweep_mfi_bb:
Profitable setups: 27 / 27
Average win rate: 87.22%
Average Profit Factor: 3.850
Average final return: 11.52%
Average trades: 20

balanced_macd_sweep_mfi:
Profitable setups: 27 / 27
Average win rate: 73.48%
Average Profit Factor: 1.485
Average final return: 6.44%
Average trades: 31

volume_safe_macd_sweep_bb:
Profitable setups: 27 / 27
Average win rate: 73.12%
Average Profit Factor: 1.458
Average final return: 6.19%
Average trades: 31
```

The result suggests that the rules are not dependent on only one exact TP / SL / Horizon combination.

---

## `src/walk_forward_rule_test.py`

Adds a more realistic time-based rule evaluation.

Current execution logic:

```text
The signal is confirmed at candle close
Entry occurs at the next candle open
TP and SL are checked from the entry candle
Fees and slippage are included
Overlapping positions are prevented
Timeout exits are included
TP and SL in the same candle are treated as a loss
```

Fixed test settings:

```text
TP: 1.00%
SL: 1.50%
Horizon: 72
Round-trip cost: 0.14%
```

---

# Historical Machine Learning Baseline

The earlier machine learning research found the following candidate:

```text
TP: 3.00%
SL: 1.50%
Horizon: 48
Probability threshold: 0.503621
```

Historical test result:

```text
Trades: 100
Win Rate: 41.00%
Profit Factor: 1.212
Final Return: +19.78%
Max Drawdown: -23.85%
```

This result remains useful as a historical ML baseline.

However, it is not currently considered the final strategy because:

```text
The model AUC was close to random
Validation was weaker than testing
Drawdown was high
The threshold may depend on a particular market regime
The model requires stronger walk-forward validation
```

The rule-based research was added to discover stronger and more explainable entry conditions before returning to ML integration.

---

# Current Rule-Based Strategy Research

## Strategy Concept

The current strategy family focuses on short-term reversals after a liquidity sweep.

General idea:

```text
The price moves below a recent low
Liquidity is swept below the market
The candle recovers
Bullish momentum begins to appear
The strategy enters for a short-term rebound
```

In simple form:

```text
Liquidity Sweep Low
+ Bullish Momentum
+ Oversold or low-price context
= Potential short-term rebound
```

---

## Rule 1: Strict High-Confidence Rule

Rule name:

```text
strict_macd_sweep_mfi_bb
```

Conditions:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40
AND BB Position < 0.35
```

Time-separated result for 2023–2026:

```text
Trades: 16
Wins: 14
Losses: 2
Win Rate: 87.50%
Profit Factor: 3.671
Expectancy per trade: +0.55%
Final Return: +9.07%
Max Drawdown: -1.64%
Average holding period: 2.81 candles
Timeout exits: 0
```

Interpretation:

```text
Highest quality
Lowest number of trades
Possible high-confidence signal
Not enough trades to treat 87.50% as guaranteed
```

---

## Rule 2: Volume-Safe Rule

Rule name:

```text
volume_safe_macd_sweep_bb
```

Conditions:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND BB Position < 0.35
AND volume_zscore_50 <= 1.0
```

Time-separated result for 2023–2026:

```text
Trades: 23
Wins: 18
Losses: 5
Win Rate: 78.26%
Profit Factor: 1.888
Expectancy per trade: +0.32%
Final Return: +7.41%
Max Drawdown: -3.25%
Average holding period: 2.13 candles
Timeout exits: 0
```

Interpretation:

```text
Best current practical candidate
More trades than the strict rule
Lower drawdown than the balanced rule
Avoids abnormal volume conditions
```

---

## Rule 3: Balanced Rule

Rule name:

```text
balanced_macd_sweep_mfi
```

Conditions:

```text
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40
```

Time-separated result for 2023–2026:

```text
Trades: 22
Wins: 17
Losses: 5
Win Rate: 77.27%
Profit Factor: 1.783
Expectancy per trade: +0.29%
Final Return: +6.49%
Max Drawdown: -4.84%
Average holding period: 2.59 candles
Timeout exits: 0
```

Interpretation:

```text
Simpler rule
Good win rate
Higher drawdown than the Volume-Safe rule
Useful candidate for future comparison
```

---

# Realistic Entry Verification

The strategy originally entered using the signal candle close.

It was updated to use:

```text
Signal confirmed at candle close
Entry at next candle open
```

A separate verification confirmed that the entry prices were actually different from the signal candle closing prices.

Selected trade entry gaps were approximately between:

```text
-0.14%
and
+0.30%
```

Average entry gaps:

```text
Balanced rule: approximately +0.0185%
Strict rule: approximately -0.0009%
Volume-Safe rule: approximately -0.0063%
```

The strategy results remained almost unchanged because most entry gaps were small compared with:

```text
TP: 1.00%
SL: 1.50%
```

This confirms that the next-candle execution logic is active.

---

# Important Interpretation of the Current Results

The current results are promising, but several limitations remain.

## Small Sample Size

The strict strategy produced only:

```text
16 trades during 2023–2026
```

Therefore:

```text
87.50% is the observed historical win rate
not a guaranteed true future win rate
```

## Time-Separated but Not Fully Untouched

The project reports results by year and future period.

However, the full historical period was visible while the strategy was being discovered.

Therefore, the current result is:

```text
Time-separated historical validation
```

It is not a completely untouched out-of-sample experiment.

A clean future test requires:

```text
New candles collected after the strategy is frozen
or
Paper trading without modifying the strategy
```

## Current Trade Frequency Is Low

The current rules do not produce one trade every 1 to 3 days.

The strict rule is very selective.

The desired future frequency should be reached through multiple strategies and assets.

---

# Immediate Next Step

The next development task is:

```text
Execution Stress Test
```

The purpose is to determine whether the strategy remains profitable under worse execution conditions.

## Planned Entry Delays

```text
0 candles
1 candle
2 candles
```

## Planned Total Trading Costs

```text
0.14%
0.20%
0.30%
```

## Planned Additional Adverse Entry Slippage

```text
0.00%
0.05%
0.10%
```

## Required Metrics

```text
Trades
Wins
Losses
Win Rate
Profit Factor
Expectancy
Final Return
Max Drawdown
Average holding period
```

## Minimum Acceptable Stress-Test Result

```text
Profit Factor > 1.20
Expectancy > 0
Final Return > 0
Max Drawdown < 10%
```

If the rules survive this test, the next step is integration into the main strategy backtester.

---

# Main Development Roadmap

## Phase 1: Validate the Current Liquidity Sweep Strategy

Tasks:

```text
Complete the Execution Stress Test
Test delayed entry
Test higher costs
Test adverse slippage
Freeze the current rules
Start paper trading
Collect new unseen candles
Compare paper-trading results with historical results
```

---

## Phase 2: Position Management

Add a complete trading state machine:

```text
FLAT
→ BUY
→ HOLD
→ SELL
→ FLAT
```

Requirements:

```text
Do not generate repeated BUY actions while already in a trade
Allow only one active position per strategy and asset
Record the real entry and exit
Exit at TP
Exit at SL
Exit at timeout
Support future indicator exits
Support future trailing stops
```

Future exit methods:

```text
Fixed TP / SL
Trailing stop
Time-based exit
Indicator-based exit
Partial take profit
Break-even stop
ML-based exit probability
```

---

## Phase 3: Build a Strategy Research Library

The project should gradually test all important crypto strategy families.

Each strategy must have its own research file or modular rule.

### Trend-Following Strategies

```text
EMA trend alignment
Moving-average crossover
ADX trend strength
Higher-high and higher-low structures
Momentum continuation
Trend pullbacks
```

### Breakout Strategies

```text
Resistance breakout
Rolling-high breakout
Range breakout
Volatility breakout
Breakout with volume confirmation
Breakout and retest
False-breakout avoidance
```

### Mean-Reversion Strategies

```text
RSI oversold reversal
Bollinger Band reversal
Z-Score reversion
ATR deviation
Distance-from-EMA reversion
Extreme candle reversion
```

### Liquidity Strategies

```text
Liquidity Sweep Low
Liquidity Sweep High
Stop-hunt reversal
Sweep and reclaim
Equal-high and equal-low liquidity
Previous-day high and low sweeps
Session liquidity sweeps
```

### Volume Strategies

```text
Volume spike
Volume exhaustion
Volume-price divergence
OBV confirmation
MFI confirmation
Low-volume pullback
Abnormal-volume avoidance
```

### Volatility Strategies

```text
ATR expansion
Bollinger squeeze
Volatility contraction
Volatility expansion
Post-expansion pullback
Dynamic TP and SL based on ATR
```

### Market Structure Strategies

```text
Support and resistance
Higher highs and higher lows
Lower highs and lower lows
Market structure breaks
Change of character
Trend reversal structures
Range detection
```

### Candlestick and Chart Pattern Research

```text
Bullish engulfing
Bearish engulfing
Pin bars
Hammer candles
Shooting stars
Inside bars
Outside bars
Double tops
Double bottoms
Triangles
Flags
Wedges
Head and shoulders
Inverse head and shoulders
Channels
Ranges
```

Chart patterns must be encoded objectively.

They should not depend on subjective visual interpretation.

---

## Phase 4: Multi-Timeframe Research

Future tests should include:

```text
15-minute entries with 1-hour context
1-hour entries with 4-hour trend
1-hour entries with daily market regime
4-hour entries with daily trend
```

Example:

```text
The 1-hour chart generates the entry
The 4-hour chart confirms the trend
The daily chart determines the market regime
```

The system should test whether multi-timeframe confirmation improves:

```text
Win rate
Profit Factor
Drawdown
Signal quality
```

---

## Phase 5: Market Regime Detection

The system should classify the market as:

```text
Bull trend
Bear trend
Sideways range
High volatility
Low volatility
Risk-on
Risk-off
```

Different strategies should be activated in different regimes.

Example:

```text
Trend strategy in trending markets
Mean reversion in sideways markets
Liquidity sweep strategy during volatile reversals
Breakout strategy after volatility contraction
```

---

## Phase 6: Test More Crypto Assets

Future assets:

```text
BTC
ETH
SOL
BNB
XRP
DOGE
LINK
AVAX
TRB
Other liquid altcoins
```

Each rule should be classified as:

```text
Asset-specific
Sector-specific
General crypto strategy
```

The same strategy should not automatically use the same TP, SL, or Horizon on all assets.

---

## Phase 7: Add Crypto-Native Data

Future data sources:

```text
Funding rates
Open interest
Liquidation data
Long / short ratio
Futures basis
Order book imbalance
Bid and ask depth
Exchange inflows
Exchange outflows
Whale activity
On-chain activity
Stablecoin flows
News sentiment
Social sentiment
```

These features should be added gradually and tested independently.

---

## Phase 8: Strategy Ranking Engine

The future strategy engine should rank every strategy using:

```text
Win Rate
Profit Factor
Expectancy
Final Return
Maximum Drawdown
Number of Trades
Average Holding Time
Yearly Stability
Monthly Stability
Robustness
Execution Stress Performance
Out-of-Sample Performance
Paper-Trading Performance
```

The ranking engine should penalize:

```text
Very small trade samples
High drawdown
Unstable yearly performance
Overfitted parameters
Strategies that only work in one market regime
Strategies that require perfect execution
```

---

## Phase 9: Gradual Strategy Integration

Validated strategies should be added one by one.

The system should not combine all strategies immediately.

Integration process:

```text
Strategy A validated
→ Add Strategy A

Strategy B validated
→ Compare with Strategy A

Strategy C validated
→ Check overlap and correlation

Combine only complementary strategies
```

The combined system should avoid:

```text
Opening the same trade from several identical strategies
Taking several highly correlated positions
Duplicating risk
Increasing exposure unintentionally
```

---

## Phase 10: Machine Learning Integration

After several rule-based strategies are validated, ML can be used to improve decision-making.

Possible architecture:

```text
Rule engine generates candidates
→ ML model ranks candidates
→ Risk engine checks exposure
→ Position manager opens or rejects trade
```

Possible ML tasks:

```text
Predict trade success probability
Rank trade candidates
Detect market regime
Predict expected return
Predict expected drawdown
Decide whether to skip a rule signal
Select the best strategy for the current market
Select dynamic TP and SL
Predict exit quality
```

Future model comparisons:

```text
LightGBM
CatBoost
XGBoost
Random Forest
Logistic Regression
Neural Networks
LSTM
Temporal Convolution
Transformers
```

More complex models should only be used if they outperform simpler models in time-based validation.

---

## Phase 11: Risk Management

Future risk management should include:

```text
Fixed percentage risk per trade
Volatility-based position sizing
Maximum daily loss
Maximum weekly loss
Maximum drawdown limit
Maximum open positions
Maximum exposure per asset
Maximum correlated exposure
Loss-streak protection
Automatic trading pause
Capital protection mode
```

The system should optimize:

```text
Survival first
Consistency second
Growth third
```

---

## Phase 12: Paper Trading and Live Monitoring

Before real trading:

```text
Freeze strategy rules
Run paper trading
Collect live signals
Record expected entries
Record actual executable prices
Measure real slippage
Measure missed trades
Compare live results with historical results
```

Minimum paper-trading period should include:

```text
Different volatility conditions
Bullish periods
Bearish periods
Sideways periods
A meaningful number of trades
```

Only after successful paper trading should live execution be considered.

---

## Phase 13: Live System Development

Possible future components:

```text
Exchange API connection
Real-time candle updates
Signal scheduler
Position database
Telegram alerts
Dashboard
TradingView integration
Order execution
Stop and target monitoring
Error handling
API reconnect logic
Audit logs
Emergency stop
```

Live trading development must come after validation, not before it.

---

# Reporting Roadmap

Future reports should include:

```text
Equity curves
Yearly performance
Monthly performance
Weekly performance
Strategy comparison
Asset comparison
Timeframe comparison
Entry-delay comparison
Cost sensitivity
Drawdown periods
Profit distribution
Loss distribution
Holding-time distribution
Best trades
Worst trades
Missed signals
Strategy correlations
Portfolio exposure
```

---

# Current Priority Order

The project should continue in this exact order:

```text
1. Execution Stress Test
2. Main backtest integration
3. BUY / HOLD / SELL state management
4. Paper-trading preparation
5. Test additional strategy families
6. Test additional assets
7. Test additional timeframes
8. Build strategy-ranking engine
9. Combine validated strategies gradually
10. Integrate machine learning
11. Add advanced risk management
12. Build alerts and live monitoring
13. Consider live execution only after validation
```

---

# Installation

Create the virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

# How to Run

## Full Original ML Pipeline

```powershell
python main.py
```

## Build Features

```powershell
python -m src.feature_engineering
```

## Build Labels

```powershell
python -m src.labeling
```

## Run Indicator Research

```powershell
python -m src.indicator_research
```

## Run Target Matrix Research

```powershell
python -m src.target_matrix_research
```

## Run Base Filter Research

```powershell
python -m src.base_filter_research
```

## Run Rule Time Report

```powershell
python -m src.rule_time_report
```

## Run Robustness Test

```powershell
python -m src.rule_robustness_test
```

## Run Current Time-Based Test

```powershell
python -m src.walk_forward_rule_test
```

---

# Suggested Prompt for the Next AI Assistant

```text
I am continuing an existing Python crypto quant trading research project.

GitHub repository:
https://github.com/zayed70010/trb-ai-quant-trading

Do not restart the project and do not rename the existing files without a strong reason.

The current main asset is TRB/USDT on the 1-hour timeframe.

BTC and ETH are currently used as market-context features.

The processed dataset currently contains:
50,489 rows
84 features
Period: 2020-09-06 to 2026-06-12

The project includes:
data collection
feature engineering
trade labeling
LightGBM training
backtesting
evaluation
threshold optimization
parameter sweep
Optuna experiments
indicator research
target matrix research
rule filter research
time reports
robustness testing
time-based rule testing

Important corrections already completed:

1. Raw market data is sorted chronologically.
2. Duplicate timestamps are removed.
3. Required OHLCV columns are validated.
4. label indexing was fixed.
5. entry_bar_index is preserved.
6. label_exit_index uses the original candle index.
7. label_exit_bars stores the real holding duration.
8. Research scripts use the corrected original indexes.
9. The current realistic rule simulation confirms the signal at candle close.
10. Entry happens at the next candle open.
11. TP and SL are checked from the entry candle.
12. Costs and slippage are included.
13. Overlapping positions are prevented.
14. TP and SL in the same candle are treated conservatively as a loss.
15. Timeout exits are included.

Current rule settings:
TP = 1.00%
SL = 1.50%
Horizon = 72 candles
Round-trip cost = approximately 0.14%

Current rules:

Strict:
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40
AND BB Position < 0.35

Time-separated result for 2023–2026:
16 trades
14 wins
2 losses
87.50% win rate
3.671 Profit Factor
+0.55% expectancy per trade
+9.07% final return
-1.64% max drawdown

Volume Safe:
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND BB Position < 0.35
AND volume_zscore_50 <= 1

Result:
23 trades
18 wins
5 losses
78.26% win rate
1.888 Profit Factor
+0.32% expectancy
+7.41% return
-3.25% max drawdown

Balanced:
MACD > MACD Signal
AND liquidity_sweep_low_20 = 1
AND MFI < 40

Result:
22 trades
17 wins
5 losses
77.27% win rate
1.783 Profit Factor
+0.29% expectancy
+6.49% return
-4.84% max drawdown

The current results are promising, but the sample is small.

The 2023–2026 period is time-separated but was visible during strategy discovery, so it is not a completely untouched out-of-sample test.

Do not claim that the observed win rates are guaranteed.

The full long-term objective is:

Build a modular system that tests many strategies, chart patterns, indicators, assets, timeframes, and market regimes.

Test each strategy separately.

Reject unstable strategies.

Gradually combine only strategies that pass robustness, execution stress, time-based validation, and paper trading.

The desired future frequency is approximately one qualified trade every 1 to 3 days.

This frequency should be achieved by combining multiple validated strategies, coins, and timeframes—not by weakening one strategy.

The immediate next task is:

Create an Execution Stress Test for the three current rules.

Test:

Entry delays:
0 candles
1 candle
2 candles

Total costs:
0.14%
0.20%
0.30%

Additional adverse entry slippage:
0.00%
0.05%
0.10%

Report:
Trades
Wins
Losses
Win Rate
Profit Factor
Expectancy
Final Return
Max Drawdown
Average holding bars

Minimum acceptable result:
Profit Factor > 1.20
Expectancy > 0
Final Return > 0
Max Drawdown < 10%

After the Execution Stress Test, the next phase is to integrate the validated rules into the main backtest using:

FLAT → BUY → HOLD → SELL
```

---

# GitHub Notes

Do not commit:

```text
venv/
.venv/
__pycache__/
*.pyc
data/raw/
data/processed/
models/
.env
.DS_Store
.vscode/
```

Generated reports may be ignored if they become large.

Recommended `.gitignore`:

```gitignore
venv/
.venv/
__pycache__/
*.pyc

data/raw/
data/processed/

models/

.env
.DS_Store
.vscode/
```

---

# Final Note

The project has discovered a promising liquidity-sweep reversal strategy family.

The current rules survived:

```text
Indicator testing
Filter testing
TP / SL / Horizon robustness testing
Trade-index correction
No-overlap simulation
Trading-cost simulation
Time-based reporting
Next-candle-open execution
```

The next task is not to add more indicators immediately.

The next task is to verify that the current strategy survives delayed execution, higher costs, and adverse slippage.

After that, the project can begin integrating the strategy into a full position-management system and gradually expand toward the complete multi-strategy crypto research objective.
