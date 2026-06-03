# Walk-Forward Statistical Arbitrage Engine (BANK NIFTY Equities)

An institutional-grade, end-to-end pairs trading pipeline designed to dynamically scan, model, and execute statistical arbitrage strategies across the NIFTY Bank universe. 

This engine is built to rigorously test mean-reverting mathematical models against the physical constraints of the National Stock Exchange (NSE) derivatives market, explicitly accounting for integer lot-size tracking errors, asymmetric Securities Transaction Tax (STT) friction, and overnight gap risk.

## Key Architecture & Features

1.  **Dynamic Cointegration Screening:** 
    Scans the universe during in-sample training windows to identify structural cointegration using Augmented Dickey-Fuller (ADF) tests, optimizing for capital lock-up via Ornstein-Uhlenbeck half-life modeling.
2.  **State-Space Dynamic Hedging:** 
    Utilizes a **Kalman Filter** to continuously track the hedge ratio ($\beta$), updating the spread calculation dynamically based on the covariance of recent noise rather than relying on a static OLS beta.
3.  **Machine Learning Regime Filter:** 
    Integrates a **Gaussian Hidden Markov Model (HMM)** trained via the Baum-Welch algorithm to classify market regimes, actively halting execution during toxic, trending environments to prevent whipsaw losses.
4.  **Institutional Execution Module:** 
    A true-to-market F&O portfolio manager that rigorously enforces daily mark-to-market margin accounting, strict lot-size truncation, and Indian market microstructure friction (0.0125% STT on the sell-leg, plus slippage/brokerage).
5.  **EWMA Volatility-Targeting Risk Engine:** 
    Autonomously scales daily notional exposure using an Exponentially Weighted Moving Average (EWMA) of spread volatility, isolating the mathematical edge from absolute capital constraints. Features a hard stop-loss circuit breaker to blacklist fundamentally broken pairs during macro Black Swan events or corporate actions.

## System Components

The codebase is heavily modularized via Object-Oriented Programming (OOP):
1. `DataHandler`: Manages Yahoo Finance data ingestion, alignment, and cleaning.
2. `PairSelector`: Executes matrix-wide statistical tests (ADF, Half-life) to identify the optimal trading pair per epoch.
3. `StatArbModel`: Houses the statistical mathematics (Kalman Filter state-means, HMM regime predictions, rolling Z-scores).
4. `PortfolioManager`: The execution engine handling margin, lot-size rounding, transaction costs, and circuit breakers.

## How to Run

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Execute the engine: `python main.py`
The engine will autonomously scan the Bank Nifty universe, train the models, execute the Walk-Forward optimization, and output a final Quantitative Tear Sheet alongside a matplotlib equity curve.

## Out-Of-Sample Performance (2017 - 2025)

*Tested on the top 5 constituents of the NIFTY BANK Index with a starting capital of ₹10,000,000.*

![Master Equity Curve](equity_curve.png)

```text
==================================================
              PERFORMANCE TEAR SHEET              
==================================================
Initial Capital:      ₹10,000,000.00
Final Capital:        ₹10,311,969.87
Total Return:         3.12%
CAGR:                 0.35%
Annualized Vol:       7.13%
Max Drawdown:         -18.92%
Sharpe Ratio (6% RF): -0.76
Calmar Ratio:         0.02
==================================================
```

## Disclaimer

This project is for research and educational purposes only. It does not constitute financial advice. The inclusion of trading friction and margin accounting is for simulation realism and does not guarantee live-market profitability.