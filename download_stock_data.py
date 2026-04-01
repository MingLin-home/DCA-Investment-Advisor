'''
Usage:
python download_stock_data.py <output_dir> [--from <from_date>] [--to <to_date>]

Download stock data to <output_dir>.

Read config_dict from config.yaml
For each etf symbol in config_dict["etf_symbols"], download its data to ${output_dir}/${stock_symbol}.csv

Optional:
from_date and to_date:
- If given, only download the date from "from_date" to "to_date". Date is given in YYYY-mm-dd format.
- If not given, by default, download from 10 years ago until today

Output csv format:

It must have these columns:
- "date": in YYYY-mm-dd format. The date must be continuous, including market close days (such as holiday or weekend).
- "avg_price": average price of the date, e.g. mean of open + close price.
- "earning": the earning per share at that day.

If some data is missing, leave it blank.

Download each symbol in config_dict["index_symbols'] to ${output_dir}/${index_symbol}.csv:
- For VIX, only download its value and date, as it does not have earning or price.

'''

from __future__ import annotations

import argparse
import datetime as dt
import os
from typing import Iterable, Optional

import pandas as pd
import yfinance as yf
import yaml


def _parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def _default_date_range() -> tuple[dt.date, dt.date]:
    today = dt.date.today()
    return today - dt.timedelta(days=365 * 10), today


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _symbol_to_yf(symbol: str) -> str:
    if symbol.upper() == "VIX" and not symbol.startswith("^"):
        return "^VIX"
    return symbol


def _download_price_data(
    symbol: str,
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    yf_symbol = _symbol_to_yf(symbol)
    end_exclusive = end_date + dt.timedelta(days=1)
    data = yf.download(
        yf_symbol,
        start=start_date.isoformat(),
        end=end_exclusive.isoformat(),
        progress=False,
        auto_adjust=False,
    )
    if data.empty:
        return pd.DataFrame(columns=["date", "avg_price"])

    data = data.reset_index()
    data["date"] = pd.to_datetime(data["Date"]).dt.date
    data["avg_price"] = (data["Open"] + data["Close"]) / 2.0
    return data[["date", "avg_price"]]


def _download_eps_series(
    symbol: str,
    date_index: Iterable[dt.date],
) -> pd.Series:
    eps_series = pd.Series(index=pd.Index(date_index, name="date"), dtype="float64")
    eps_series[:] = pd.NA
    try:
        ticker = yf.Ticker(symbol)
        earnings = ticker.get_earnings_dates(limit=1000)
        if earnings is None or earnings.empty:
            return eps_series
        earnings = earnings.reset_index()
        date_col = "Earnings Date" if "Earnings Date" in earnings.columns else "Date"
        eps_col = "EPS Actual" if "EPS Actual" in earnings.columns else None
        if eps_col is None:
            return eps_series
        earnings["date"] = pd.to_datetime(earnings[date_col]).dt.date
        for row in earnings.itertuples(index=False):
            if getattr(row, "date") in eps_series.index:
                eps_series.loc[getattr(row, "date")] = getattr(row, "EPS_Actual")
    except Exception:
        return eps_series
    return eps_series


def _build_full_date_frame(
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D").date
    return pd.DataFrame({"date": dates})


def _write_stock_csv(
    symbol: str,
    output_dir: str,
    start_date: dt.date,
    end_date: dt.date,
) -> None:
    date_frame = _build_full_date_frame(start_date, end_date)
    price_data = _download_price_data(symbol, start_date, end_date)
    merged = date_frame.merge(price_data, on="date", how="left")
    eps_series = _download_eps_series(_symbol_to_yf(symbol), merged["date"])
    merged["earning"] = eps_series.values
    merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
    merged.to_csv(os.path.join(output_dir, f"{symbol}.csv"), index=False)


def _write_vix_csv(
    symbol: str,
    output_dir: str,
    start_date: dt.date,
    end_date: dt.date,
) -> None:
    date_frame = _build_full_date_frame(start_date, end_date)
    data = _download_price_data(symbol, start_date, end_date)
    data = data.rename(columns={"avg_price": "value"})
    merged = date_frame.merge(data, on="date", how="left")
    merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
    merged.to_csv(os.path.join(output_dir, f"{symbol}.csv"), index=False)


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download stock data")
    parser.add_argument("output_dir", help="Directory for output csvs")
    parser.add_argument("--from", dest="from_date", help="Start date YYYY-mm-dd")
    parser.add_argument("--to", dest="to_date", help="End date YYYY-mm-dd")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    return parser.parse_args()


def _resolve_date_range(
    from_date: Optional[str],
    to_date: Optional[str],
) -> tuple[dt.date, dt.date]:
    if from_date and to_date:
        return _parse_date(from_date), _parse_date(to_date)
    if from_date and not to_date:
        return _parse_date(from_date), dt.date.today()
    if to_date and not from_date:
        return _default_date_range()[0], _parse_date(to_date)
    return _default_date_range()


def main() -> None:
    args = _parse_args()
    config = _load_config(args.config)
    output_dir = args.output_dir
    _ensure_dir(output_dir)

    start_date, end_date = _resolve_date_range(args.from_date, args.to_date)

    etf_symbols = config.get("etf_symbols", [])
    index_symbols = config.get("index_symbols", [])

    for symbol in etf_symbols:
        _write_stock_csv(symbol, output_dir, start_date, end_date)

    for symbol in index_symbols:
        if symbol.upper() == "VIX":
            _write_vix_csv(symbol, output_dir, start_date, end_date)
        else:
            _write_stock_csv(symbol, output_dir, start_date, end_date)


if __name__ == "__main__":
    main()
