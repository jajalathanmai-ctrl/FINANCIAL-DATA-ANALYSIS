import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf

# Set plotting style for clean visuals
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# ==========================================
# STEP 1: DATA ACQUISITION & INGESTION
# ==========================================


def load_stock_data(ticker, start_date, end_date):
    """Downloads historical stock data from Yahoo Finance."""
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    df = yf.download(ticker, start=start_date, end=end_date)

    # Flatten multi-level column index if returned by yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


# ==========================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================


def perform_eda(df, ticker):
    """Analyzes and prints basic characteristics of the dataset."""
    print(f"\n--- EDA for {ticker} ---")
    print(f"Dataset Shape: {df.shape}")
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Calculate daily returns to understand volatility
    df["Daily_Return"] = df["Adj Close"].pct_change()

    print("\nStatistical Summary:")
    print(df[["Adj Close", "Volume", "Daily_Return"]].describe())

    return df


# ==========================================
# STEP 3: FEATURE ENGINEERING (INDICATORS)
# ==========================================


def compute_technical_indicators(df, short_window=20, long_window=50):
    """Calculates short-term and long-term Simple Moving Averages (SMA)."""
    df["SMA_Short"] = df["Adj Close"].rolling(window=short_window).mean()
    df["SMA_Long"] = df["Adj Close"].rolling(window=long_window).mean()
    return df


# ==========================================
# STEP 4: PREDICTION STRATEGY & BACKTESTING
# ==========================================


def backtest_crossover_strategy(df):
    """Generates trading signals based on SMA Crossover and backtests returns.

    Signal = 1 (Buy) when Short SMA crosses above Long SMA.
    Signal = 0 (Sell/Hold cash) otherwise.
    """
    df["Signal"] = 0.0
    # Create signals after the long window is populated
    df.iloc[50:, df.columns.get_loc("Signal")] = np.where(
        df["SMA_Short"].iloc[50:] > df["SMA_Long"].iloc[50:], 1.0, 0.0
    )

    # Generate trading orders (1.0 = Buy order, -1.0 = Sell order)
    df["Position"] = df["Signal"].diff()

    # Calculate Strategy Returns
    # Market return is based on Adj Close price changes
    df["Market_Return"] = df["Adj Close"].pct_change()
    # Strategy return applies the previous day's signal to today's market return
    df["Strategy_Return"] = df["Market_Return"] * df["Signal"].shift(1)

    # Cumulative Returns calculation
    df["Cum_Market_Return"] = (1 + df["Market_Return"].fillna(0)).cumprod() - 1
    df["Cum_Strategy_Return"] = (
        1 + df["Strategy_Return"].fillna(0)
    ).cumprod() - 1

    return df


# ==========================================
# STEP 5: VISUALIZATION & FINDINGS
# ==========================================


def plot_results(df, ticker):
    """Generates visual plots for trends, signals, and performance comparison."""
    # Plot 1: Stock Price, SMAs, and Trade Signals
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df["Adj Close"], label="Close Price", alpha=0.5)
    plt.plot(df.index, df["SMA_Short"], label="20-Day SMA", linestyle="--")
    plt.plot(df.index, df["SMA_Long"], label="50-Day SMA", linestyle="--")

    # Plot Buy Signals
    plt.plot(
        df[df["Position"] == 1.0].index,
        df["SMA_Short"][df["Position"] == 1.0],
        "^",
        markersize=10,
        color="g",
        label="Buy Signal",
        lw=0,
    )

    # Plot Sell Signals
    plt.plot(
        df[df["Position"] == -1.0].index,
        df["SMA_Short"][df["Position"] == -1.0],
        "v",
        markersize=10,
        color="r",
        label="Sell Signal",
        lw=0,
    )

    plt.title(f"{ticker} - Moving Average Crossover Signals")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()

    # Plot 2: Cumulative Strategy Performance vs Market Benchmark
    plt.figure(figsize=(14, 6))
    plt.plot(
        df.index,
        df["Cum_Market_Return"] * 100,
        label="Market Return (Buy & Hold)",
        color="gray",
    )
    plt.plot(
        df.index,
        df["Cum_Strategy_Return"] * 100,
        label="SMA Strategy Return",
        color="blue",
    )
    plt.title(f"Performance Comparison: SMA Strategy vs Buy & Hold ({ticker})")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Returns (%)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    # Define parameters (Using Apple Inc. as a real-world case study)
    TICKER_SYMBOL = "AAPL"
    START = "2023-01-01"
    END = "2026-01-01"

    # Execute end-to-end pipeline
    raw_data = load_stock_data(TICKER_SYMBOL, START, END)

    if not raw_data.empty:
        eda_data = perform_eda(raw_data, TICKER_SYMBOL)
        engineered_data = compute_technical_indicators(eda_data)
        final_data = backtest_crossover_strategy(engineered_data)

        # Print final outcome summary metrics
        final_market_perf = final_data["Cum_Market_Return"].iloc[-1] * 100
        final_strat_perf = final_data["Cum_Strategy_Return"].iloc[-1] * 100

        print("\n--- PERFORMANCE CONCLUSIONS ---")
        print(
            f"Total Market Return (Buy & Hold): {final_market_perf:.2f}%"
        )
        print(f"Total Algorithmic Strategy Return: {final_strat_perf:.2f}%")

        if final_strat_perf > final_market_perf:
            print("Conclusion: The SMA Strategy OUTPERFORMED the market.")
        else:
            print("Conclusion: The SMA Strategy UNDERPERFORMED the market.")

        # Display the generated charts
        plot_results(final_data, TICKER_SYMBOL)
    else:
        print("Data download failed. Please verify ticker symbols or dates.")
