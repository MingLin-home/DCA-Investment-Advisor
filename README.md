# DCA Investment Advisor

An experimental toolkit for exploring dollar-cost averaging (DCA) strategies with simple machine learning models.

## Disclaimer

This is a personal research project. It is **not** investing advice. Markets are risky and you could lose money if you follow these suggestions blindly. Review the code, understand the assumptions, and take responsibility for every trade.

## What It Does

- Downloads daily historical prices (and optional EPS data) for the tickers in your config.
- Fills gaps, normalizes the timeline, and stores clean CSVs for downstream modelling.
- Fits a simple trend forecast so the strategy can reason about expected price movement and uncertainty.
- Simulates many noisy price paths and grid-searches a parametric DCA rule to maximize risk-adjusted returns.
- Reports the top-ranked buy strategy and saves full search results for manual inspection.

## Requirements

- Python 3.11 (other 3.10+ versions might work, but the project is tested with 3.11).
- `pip` or `conda` to install dependencies from `requirements.txt`. Key libraries: `yfinance`, `pandas`, `torch`, `matplotlib`, `pyyaml`.

## Installation

```bash
# (optional) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```


## Run

```
python download_stock_data.py ./outputs/stock_data
```

## License

This project is distributed under the terms of the [MIT License](LICENSE).
