# Real-World Financial Data Analysis & Algorithmic Trading Strategy

This project delivers an end-to-end data science pipeline focused on the **Finance Domain**. It fetches real-world historical stock data using the Yahoo Finance API, performs Exploratory Data Analysis (EDA), engineers moving average indicators, and backtests a Quantitative Trading Strategy.

## 🚀 Project Overview
- **Domain**: Finance / Quantitative Asset Management
- **Dataset**: Live historical stock price metrics (Open, High, Low, Close, Volume, Adjusted Close)
- **Core Methodology**: Dual Simple Moving Average (SMA) Crossover Strategy (20-day vs. 50-day windows)
- **Key Outcomes**: Automated transaction signal flags, portfolio return tracking, and baseline comparative analysis.

## 📁 Repository Structure
```text
├── .gitattributes          # Git configuration files
├── requirements.txt         # Package dependencies
├── main.py                  # Core analysis and trading logic script
├── historical_stock_data.csv# Exported baseline raw data asset
└── README.md                # Project documentation
```

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd financial-analysis-strategy
   ```

2. **Set up a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage
Run the pipeline directly from your terminal terminal:
```bash
python main.py
```

## 📊 Visualizations & Output Expectations
The execution pipeline auto-generates two primary figures to evaluate strategy health:
1. **Trend Signal Chart**: Tracks equity closes alongside short/long indicator bands. It maps explicit Entry (Green up-arrows) and Exit (Red down-arrows) signal points.
2. **Performance Comparison**: Plots Cumulative Returns (%) over time. This maps the systematic SMA logic line against a traditional market Buy & Hold baseline.
