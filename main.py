import pandas as pd
import numpy as np
import yfinance as yf
import itertools
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from pykalman import KalmanFilter
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt


class DataHandler:
    """ 
    This class handles data extraction and cleaning part for all tickers
    """

    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.master_df = None

    def fetch_data(self):
        # Downloads and segregates the desired data from the raw Yahoo Finance extracted data for all tickers
        self.master_df = yf.download(
            self.tickers, start=self.start_date, end=self.end_date, interval='1d')
        self.master_df = self.master_df[['Open', 'Close']].ffill().dropna()

    def get_pair_prices(self, stock_y, stock_x):
        # Extracts the Open and Close series for a particular ticker pair
        close_y = self.master_df[('Close', stock_y)]
        close_x = self.master_df[('Close', stock_x)]
        open_y = self.master_df[('Open', stock_y)]
        open_x = self.master_df[('Open', stock_x)]

        return close_y, close_x, open_y, open_x


class PairSelector:
    """ 
    This class scans all the ticker combinations during the training window to find the best pair by considering ADF test results and the Ornstein Uhlenbeck half-life 
    """

    def __init__(self, master_df, tickers):
        self.master_df = master_df
        self.tickers = tickers

    def find_best_pair(self):
        # Iterates through all combinations, runs ADF tests and OU Half-Life calculations and then return the best pair
        ticker_pairs = list(itertools.combinations(self.tickers, 2))
        adf_passed_pairs = {}

        for stock_y, stock_x in ticker_pairs:

            close_y = self.master_df[('Close', stock_y)]
            close_x = self.master_df[('Close', stock_x)]

            # OLS Regression on the close price values of stock_y and stock_x
            model_1 = sm.OLS(close_y, sm.add_constant(close_x)).fit()
            alpha = model_1.params.iloc[0]
            beta = model_1.params.iloc[1]
            spread = model_1.resid

            adf_results = adfuller(spread, regression='c')

            # If close price series of the two tickers are cointegrated then calculate the half-life of mean reversion assuming it to be an OU Process
            if adf_results[1] < 0.05:

                spread_diff = spread.diff().dropna()
                spread_lag = spread.shift(1).dropna()

                model_2 = sm.OLS(
                    spread_diff, sm.add_constant(spread_lag)).fit()

                lambda_OU_process = model_2.params.iloc[1]

                half_life = np.log(1/2)/lambda_OU_process

                adf_passed_pairs[(stock_y, stock_x)] = (
                    adf_results[1], half_life)

        # ADF test passed pairs sorted by their OU process half life (shortest half life at the top)
        sorted_passed_pairs = dict(
            sorted(adf_passed_pairs.items(), key=lambda item: item[1][1]))

        if not sorted_passed_pairs:
            print("WARNING: No pairs passed the ADF Cointegration test (p < 0.05). Returning the pair with the least ADF test p-value.")
            return self.edge_case_find_best_pair()

        top_pair = next(iter(sorted_passed_pairs))
        return top_pair

    def edge_case_find_best_pair(self):

        ticker_pairs = list(itertools.combinations(self.tickers, 2))
        best_pair = tuple()
        least_p_value_ADF = 1.00

        for stock_y, stock_x in ticker_pairs:

            close_y = self.master_df[('Close', stock_y)]
            close_x = self.master_df[('Close', stock_x)]

            model_1 = sm.OLS(close_y, sm.add_constant(close_x)).fit()
            alpha = model_1.params.iloc[0]
            beta = model_1.params.iloc[1]
            spread = model_1.resid

            adf_results = adfuller(spread, regression='c')

            if adf_results[1] < least_p_value_ADF:
                least_p_value_ADF = adf_results[1]
                best_pair = (stock_y, stock_x)

        return best_pair


class StatArbModel:
    """ 
    This class trains the Kalman Filter and HMM logic for the entered pair of tickers
    """

    def __init__(self):
        self.kf = None
        self.hmm_model = None
        self.lookback_window = 20
        self.df = None

    def fit_model(self, close_y, close_x):
        # Transforming the input into Kalman Filter acceptable input format
        close_x_with_constant = sm.add_constant(close_x)
        close_x_with_constant_array = np.array(close_x_with_constant)
        kalman_ready_observations = np.expand_dims(
            close_x_with_constant_array, axis=1)

        self.kf = KalmanFilter(n_dim_obs=1, n_dim_state=2, initial_state_mean=[0, 0], initial_state_covariance=np.ones((2, 2)),
                               transition_matrices=np.eye(2), observation_matrices=kalman_ready_observations, observation_covariance=2.0, transition_covariance=np.ones((2, 2))*0.01)

        state_means, state_covs = self.kf.filter(close_y)

        kalman_alpha = state_means[:, 0]
        kalman_beta = state_means[:, 1]

        kalman_predicted_values_for_stock_Y = (
            (close_x * kalman_beta) + kalman_alpha)
        kalman_spread = close_y - kalman_predicted_values_for_stock_Y

        delta_kalman_spread = kalman_spread.diff()
        rolling_volatility_kalman_spread = kalman_spread.rolling(
            window=10).std()

        self.df = pd.DataFrame({
            'Delta': delta_kalman_spread,
            'Volatility': rolling_volatility_kalman_spread,
            'Kalman Spread': kalman_spread
        })

        self.df['Kalman Beta'] = kalman_beta
        self.df = self.df.dropna()

        hmm_input = self.df[['Delta', 'Volatility']].values

        # Initialize the Hidden Markov Model
        self.hmm_model = GaussianHMM(
            n_components=2, covariance_type='full', random_state=38)

        # Training the HMM using Baum-Welch Algorithm - figures out the mathematical transition probabilities between the two hidden states.
        self.hmm_model.fit(hmm_input)

    def generate_signals(self, close_y, close_x, entry_z_value):
        # Generates the +1, -1, 0 target positions
        # Regime prediction from the trained HMM (1->Trending, 0->Mean-reverting)

        # Doing the whole process again as we have to run out-of-sample data also
        close_x_with_constant = sm.add_constant(close_x)
        close_x_with_constant_array = np.array(close_x_with_constant)
        kalman_ready_observations = np.expand_dims(
            close_x_with_constant_array, axis=1)

        self.kf.observation_matrices = kalman_ready_observations
        state_means, state_covs = self.kf.filter(close_y)

        kalman_alpha = state_means[:, 0]
        kalman_beta = state_means[:, 1]

        kalman_predicted_values_for_stock_Y = (
            (close_x * kalman_beta) + kalman_alpha)
        kalman_spread = close_y - kalman_predicted_values_for_stock_Y

        delta_kalman_spread = kalman_spread.diff()
        rolling_volatility_kalman_spread = kalman_spread.rolling(
            window=10).std()

        # Rebuild self.df again as it could be Out-of-sample data that is passed to us
        self.df = pd.DataFrame({
            'Delta': delta_kalman_spread,
            'Volatility': rolling_volatility_kalman_spread,
            'Kalman Spread': kalman_spread
        })

        self.df['Kalman Beta'] = kalman_beta
        self.df = self.df.dropna().copy()

        # Apply the Trained HMM to predict regimes
        hmm_input = self.df[['Delta', 'Volatility']].values
        hidden_states = self.hmm_model.predict(hmm_input)
        self.df['Regime'] = hidden_states

        self.df['Rolling Mean Spread'] = self.df['Kalman Spread'].rolling(
            window=20).mean()
        self.df['Rolling Volatility Spread'] = self.df['Kalman Spread'].rolling(
            window=20).std()

        self.df['Z Score'] = (self.df['Kalman Spread'] -
                              self.df['Rolling Mean Spread'])/self.df['Rolling Volatility Spread']

        # Extracting the column to Numpy array as iloc operation in a for loop is computationally slow
        z_scores = self.df['Z Score'].values
        regimes = self.df['Regime'].values

        positions = np.zeros(len(self.df))

        # Vectorized backtesting
        for i in range(1, len(self.df)):

            if positions[i-1] == 0:

                if regimes[i] == 0 and z_scores[i] > entry_z_value:
                    positions[i] = -1
                if regimes[i] == 0 and z_scores[i] < -entry_z_value:
                    positions[i] = 1

            elif positions[i-1] == 1:

                if z_scores[i] >= 0 or regimes[i] == 1:
                    # Exit the Long Position
                    positions[i] = 0
                else:
                    positions[i] = 1

            else:  # positions[i-1] == -1

                if z_scores[i] <= 0 or regimes[i] == 1:
                    # Exit the Short Position
                    positions[i] = 0
                else:
                    positions[i] = -1

        self.df['Target Position'] = positions
        self.df = self.df.dropna()


class PortfolioManager:
    """ 
    This class handles finite capital sizing, F&O lot sizes, EWMA vol targeting, margin accounting, and absolute stop-loss tracking
    """

    def __init__(self, lot_size_dict, initial_capital=10000000.0, target_annual_vol=0.15, margin_rate=0.20, stop_loss_pct=0.03):

        self.initial_capital = initial_capital
        self.lot_size_dict = lot_size_dict
        self.target_annual_vol = target_annual_vol
        self.margin_rate = margin_rate
        self.stop_loss_pct = stop_loss_pct

        # Indian Market Friction
        self.brokerage_rate = 0.0002
        self.stt_rate_sell = 0.000125
        self.slippage_bps = 0.0002

    def run_backtest(self, signals_df, open_y, open_x, ticker_y, ticker_x):
        # Runs backtest for the entered data of the entered particular ticker pair

        self.lot_size_y = self.lot_size_dict.get(ticker_y)
        self.lot_size_x = self.lot_size_dict.get(ticker_x)

        df = signals_df.copy()
        df['Open Y'] = open_y
        df['Open X'] = open_x

        # EWMA Expected Volatility Calculation
        df['Spread Return'] = df['Kalman Spread'].diff()
        df['EWMA Vol'] = df['Spread Return'].ewm(
            alpha=0.06, adjust=False).std()
        df['EWMA Vol'] = df['EWMA Vol'].bfill()

        # Extract arrays for ultra-fast loop processing
        target_positions = df['Target Position'].shift(1).fillna(0).values
        prices_y = df['Open Y'].values
        prices_x = df['Open X'].values
        betas = df['Kalman Beta'].values
        vols = df['EWMA Vol'].values

        # State Tracking Variables
        cash = self.initial_capital
        current_pos = 0
        qty_y, qty_x = 0, 0
        entry_price_y, entry_price_x = 0, 0
        entry_equity = self.initial_capital
        stop_loss_triggered = False

        equity_curve = []

        # Daily Execution Loop
        for i in range(len(df)):
            target = target_positions[i]
            py = prices_y[i]
            px = prices_x[i]
            beta = betas[i]
            vol = vols[i] if vols[i] > 0.0001 else 0.0001

            # Mark To Market (MTM)
            unrealized_pnl = 0
            if current_pos == 1:  # Long Y, Short X
                unrealized_pnl = (py - entry_price_y) * \
                    qty_y - (px - entry_price_x) * qty_x
            elif current_pos == -1:  # Short Y, Long X
                unrealized_pnl = (entry_price_y - py) * \
                    qty_y + (px - entry_price_x) * qty_x

            total_equity = cash + unrealized_pnl

            # Close Existing Position : Forced liquidation if we lose more than the stop_loss_pct entered by the user in a single trade
            if current_pos != 0 and not stop_loss_triggered:

                drawdown_from_entry = unrealized_pnl / entry_equity

                if drawdown_from_entry <= -self.stop_loss_pct:
                    print(
                        f"   [ALERT] Stop-Loss Breached! Current Drawdown: {drawdown_from_entry*100:.2f}%. Forcing Liquidation.")

                    target = 0
                    stop_loss_triggered = True

            # If the theoretical signal finally resets to 0, reset our lockout flag for future trades
            if target == 0 and current_pos == 0:
                stop_loss_triggered = False

            # Trade Entry and Exit logic
            if target != current_pos:

                # 1. Close Existing Position
                if current_pos != 0:
                    close_notional = (qty_y * py) + (qty_x * px)
                    costs = close_notional * \
                        (self.brokerage_rate + self.slippage_bps)
                    costs += (close_notional * 0.5) * self.stt_rate_sell

                    cash += unrealized_pnl - costs
                    qty_y, qty_x = 0, 0
                    total_equity = cash

                # 2. Open New Position (Only if we aren't currently locked out by a fresh stop-loss breach)
                if target != 0 and not stop_loss_triggered:

                    entry_equity = total_equity

                    daily_risk_budget = total_equity * \
                        (self.target_annual_vol / np.sqrt(252))
                    ideal_notional = daily_risk_budget / vol

                    raw_qty_y = (ideal_notional * 0.5) / py
                    raw_qty_x = (raw_qty_y * py * beta) / px

                    qty_y = int(raw_qty_y // self.lot_size_y) * self.lot_size_y
                    qty_x = int(raw_qty_x // self.lot_size_x) * self.lot_size_x

                    required_margin = (qty_y * py + qty_x *
                                       px) * self.margin_rate
                    if required_margin > cash:
                        scale = cash / required_margin
                        qty_y = int((qty_y * scale) //
                                    self.lot_size_y) * self.lot_size_y
                        qty_x = int((qty_x * scale) //
                                    self.lot_size_x) * self.lot_size_x

                    open_notional = (qty_y * py) + (qty_x * px)
                    costs = open_notional * \
                        (self.brokerage_rate + self.slippage_bps)
                    costs += (open_notional * 0.5) * self.stt_rate_sell

                    cash -= costs
                    entry_price_y = py
                    entry_price_x = px
                    total_equity = cash

            current_pos = target
            equity_curve.append(total_equity)

        df['Portfolio Value'] = equity_curve
        return df


def generate_tear_sheet(equity_curve, initial_capital=10000000.0):
    # Calculate daily returns
    equity_curve['Daily Return'] = equity_curve['Portfolio Value'].pct_change()
    equity_curve = equity_curve.dropna()

    # Return Metrics
    final_capital = equity_curve['Portfolio Value'].iloc[-1]
    total_return = (final_capital - initial_capital) / initial_capital

    days = len(equity_curve)
    years = days / 252.0
    cagr = (final_capital / initial_capital) ** (1 / years) - 1

    # Risk Metrics
    ann_vol = equity_curve['Daily Return'].std() * np.sqrt(252)

    rolling_max = equity_curve['Portfolio Value'].cummax()
    drawdown = (equity_curve['Portfolio Value'] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Risk-Adjusted Return Metrics
    # Assuming a 6% Risk-Free Rate for the Indian Market
    risk_free_rate = 0.06
    daily_rf = risk_free_rate / 252
    excess_returns = equity_curve['Daily Return'] - daily_rf

    # Edge Case - where volatility is zero (ex. all cash)
    if excess_returns.std() > 0:
        sharpe_ratio = (excess_returns.mean() /
                        excess_returns.std()) * np.sqrt(252)
    else:
        sharpe_ratio = 0.0

    calmar_ratio = cagr / abs(max_drawdown) if max_drawdown != 0 else 0.0

    print("\n==================================================")
    print("              PERFORMANCE TEAR SHEET              ")
    print("==================================================")
    print(f"Initial Capital:      ₹{initial_capital:,.2f}")
    print(f"Final Capital:        ₹{final_capital:,.2f}")
    print(f"Total Return:         {total_return * 100:.2f}%")
    print(f"CAGR:                 {cagr * 100:.2f}%")
    print(f"Annualized Vol:       {ann_vol * 100:.2f}%")
    print(f"Max Drawdown:         {max_drawdown * 100:.2f}%")
    print(f"Sharpe Ratio (6% RF): {sharpe_ratio:.2f}")
    print(f"Calmar Ratio:         {calmar_ratio:.2f}")
    print("==================================================\n")


def main():
    # Ticker universe and F&O Configurations

    # Top 5 Companies of NIFTY BANK Index
    tickers = ['HDFCBANK.NS', 'ICICIBANK.NS',
               'AXISBANK.NS', 'SBIN.NS', 'KOTAKBANK.NS']
    nse_lot_sizes = {
        'HDFCBANK.NS': 550, 'ICICIBANK.NS': 700, 'AXISBANK.NS': 625,
        'SBIN.NS': 750, 'KOTAKBANK.NS': 2000
    }

    # Define the Walk-Forward Rolling Windows (3 Years Train -> 1 Year Trade)
    # The 'warmup_start' allows the 20-day rolling indicators to spin up before trading begins.
    windows = [
        {'train_start': '2014-01-01', 'train_end': '2016-12-31', 'warmup_start': '2016-11-15',
            'trade_start': '2017-01-01', 'trade_end': '2017-12-31'},
        {'train_start': '2015-01-01', 'train_end': '2017-12-31', 'warmup_start': '2017-11-15',
            'trade_start': '2018-01-01', 'trade_end': '2018-12-31'},
        {'train_start': '2016-01-01', 'train_end': '2018-12-31', 'warmup_start': '2018-11-15',
            'trade_start': '2019-01-01', 'trade_end': '2019-12-31'},
        {'train_start': '2017-01-01', 'train_end': '2019-12-31', 'warmup_start': '2019-11-15',
            'trade_start': '2020-01-01', 'trade_end': '2020-12-31'},
        {'train_start': '2018-01-01', 'train_end': '2020-12-31', 'warmup_start': '2020-11-15',
            'trade_start': '2021-01-01', 'trade_end': '2021-12-31'},
        {'train_start': '2019-01-01', 'train_end': '2021-12-31', 'warmup_start': '2021-11-15',
            'trade_start': '2022-01-01', 'trade_end': '2022-12-31'},
        {'train_start': '2020-01-01', 'train_end': '2022-12-31', 'warmup_start': '2022-11-15',
            'trade_start': '2023-01-01', 'trade_end': '2023-12-31'},
        {'train_start': '2021-01-01', 'train_end': '2023-12-31', 'warmup_start': '2023-11-15',
            'trade_start': '2024-01-01', 'trade_end': '2024-12-31'},
        {'train_start': '2022-01-01', 'train_end': '2024-12-31', 'warmup_start': '2024-11-15',
            'trade_start': '2025-01-01', 'trade_end': '2025-12-31'}
    ]

    current_capital = 10000000.0
    master_equity_curve = pd.DataFrame()

    for step, w in enumerate(windows):
        print(
            f"------------------------- STEP {step+1}: Trading Year {w['trade_start'][:4]} -------------------------")

        # In-Sample Data Operations
        # Extract the data for the training phase of this particular trade year
        train_data = DataHandler(tickers, w['train_start'], w['train_end'])
        train_data.fetch_data()

        # Find the absolute best pair for this specific trade year
        selector = PairSelector(train_data.master_df, tickers)
        top_pair = selector.find_best_pair()
        stock_y, stock_x = top_pair[0], top_pair[1]
        print(
            f"Top Cointegrated Pair Selected for this trading year: {stock_y} vs {stock_x}")

        close_y_train, close_x_train, _, _ = train_data.get_pair_prices(
            stock_y, stock_x)

        # Train the Kalman Filter and HMM on the training window for this trading year
        model = StatArbModel()
        model.fit_model(close_y_train, close_x_train)

        # Out-of-Sample Data Operations
        # Extract data for the trading window starting from the Warm-Up period
        trade_data = DataHandler(
            [stock_y, stock_x], w['warmup_start'], w['trade_end'])
        trade_data.fetch_data()
        close_y_trade, close_x_trade, open_y_trade, open_x_trade = trade_data.get_pair_prices(
            stock_y, stock_x)

        # Generate Signals for the daily price data of the trading period
        entry_z_value = 1.75
        model.generate_signals(close_y_trade, close_x_trade, entry_z_value)

        # We chop off the warmup data so the PortfolioManager ONLY sees data from Jan 1 onwards
        oos_signals = model.df.loc[w['trade_start']:w['trade_end']].copy()
        oos_open_y = open_y_trade.loc[w['trade_start']:w['trade_end']]
        oos_open_x = open_x_trade.loc[w['trade_start']:w['trade_end']]

        # Execute Portfolio using the carried-over capital from previous year
        portfolio = PortfolioManager(
            nse_lot_sizes, initial_capital=current_capital, target_annual_vol=0.20, margin_rate=0.20)
        equity_df = portfolio.run_backtest(
            oos_signals, oos_open_y, oos_open_x, stock_y, stock_x)

        # Update capital for the next year's loop
        current_capital = equity_df['Portfolio Value'].iloc[-1]
        print(
            f"Ending Capital for {w['trade_start'][:4]}: ₹{current_capital:,.2f}\n")

        # Append this year's out-of-sample equity curve to the master equity curve timeline
        master_equity_curve = pd.concat(
            [master_equity_curve, equity_df[['Portfolio Value']]])

    print("==================================================================")
    print(
        f"FINAL CAPITAL AFTER TRADING FROM YEAR {windows[0]['trade_start'][:4]} to {windows[-1]['trade_start'][:4]}: ₹{current_capital:,.2f}")
    print("==================================================================")

    generate_tear_sheet(master_equity_curve, 10000000.0)

    # Plot the Master Equity Curve
    plt.figure(figsize=(14, 7))
    plt.plot(master_equity_curve.index,
             master_equity_curve['Portfolio Value'], color='teal', linewidth=1.5, label='Master Equity Curve')
    plt.axhline(10000000, color='black',
                linestyle='--', label='Initial 1 Crore')

    # Add vertical lines to show the stitch points where the algorithm swaps to a new pair
    for w in windows[1:]:
        plt.axvline(pd.to_datetime(w['trade_start']),
                    color='gray', linestyle=':', alpha=0.5)

    plt.title("Institutional Walk-Forward Statistical Arbitrage (2017 - 2025)")
    plt.ylabel("Portfolio Value (INR)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
