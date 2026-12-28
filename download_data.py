"""Download daily and hourly OHLCV data from Yahoo Finance into data/."""
from pathlib import Path
import time

import yfinance as yf

# gold first; the others only add more examples of the same chart shapes
SYMBOLS = {"gold": "GC=F", "silver": "SI=F", "platinum": "PL=F", "copper": "HG=F", "oil": "CL=F",
           "gas": "NG=F", "sp500": "^GSPC", "nasdaq100": "^NDX", "dow": "^DJI",
           "eurusd": "EURUSD=X", "gbpusd": "GBPUSD=X", "usdjpy": "JPY=X"}
DATA = Path(__file__).parent / "data"

DATA.mkdir(exist_ok=True)
for name, ticker in SYMBOLS.items():
    for interval, period in (("1d", "max"), ("1h", "730d")):
        for attempt in range(5):   # Yahoo sometimes returns an empty reply
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
            if not df.empty:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"no data for {ticker} {interval}")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        # drop broken quotes (zero/negative prices, high below low)
        df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (df.High >= df.Low)]
        df.index = df.index.tz_convert("UTC").tz_localize(None)
        df.to_csv(DATA / f"{name}_{interval}.csv", index_label="Date")
        print(name, interval, len(df), df.index.min().date(), df.index.max().date())
