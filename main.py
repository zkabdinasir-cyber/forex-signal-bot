
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
import requests


# SETTINGS
SYMBOLS = {
    # MAJOR PAIRS
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",

    # CROSS PAIRS
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "EURCHF": "EURCHF=X",
    "EURCAD": "EURCAD=X",
    "EURAUD": "EURAUD=X",
    "EURNZD": "EURNZD=X",

    "GBPJPY": "GBPJPY=X",
    "GBPCHF": "GBPCHF=X",
    "GBPCAD": "GBPCAD=X",
    "GBPAUD": "GBPAUD=X",
    "GBPNZD": "GBPNZD=X",

    "AUDJPY": "AUDJPY=X",
    "AUDNZD": "AUDNZD=X",
    "AUDCAD": "AUDCAD=X",
    "AUDCHF": "AUDCHF=X",

    "NZDJPY": "NZDJPY=X",
    "NZDCAD": "NZDCAD=X",
    "NZDCHF": "NZDCHF=X",

    "CADJPY": "CADJPY=X",
    "CADCHF": "CADCHF=X",
    "CHFJPY": "CHFJPY=X",

    # GOLD
    "GOLD": "GC=F",
}
}

INTERVAL = "1h"
PERIOD = "1mo"
POLL_SECONDS = 900
MIN_CANDLES = 60

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

last_alerted = {}


# TELEGRAM
def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram not configured")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        response = requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": message},
            timeout=15,
        )
        response.raise_for_status()
        print("Telegram message sent")
        return True

    except Exception as exc:
        print("Telegram error:", exc)
        return False


# MARKET DATA
def fetch_data(ticker):
    try:
        data = yf.download(
            ticker,
            period=PERIOD,
            interval=INTERVAL,
            progress=False,
            auto_adjust=False,
            threads=False,
        )

        if not isinstance(data, pd.DataFrame) or data.empty:
            print("No data received:", ticker)
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            if ticker in data.columns.get_level_values(-1):
                data = data.xs(ticker, axis=1, level=-1)
            else:
                data.columns = data.columns.get_level_values(0)

        data.columns = [str(col).title() for col in data.columns]
        data = data.loc[:, ~data.columns.duplicated()]

        needed = ["Open", "High", "Low", "Close"]

        if not all(col in data.columns for col in needed):
            print("Missing OHLC columns:", ticker)
            return pd.DataFrame()

        data = data[needed].dropna().copy()
        return data

    except Exception as exc:
        print("Download error:", ticker, exc)
        return pd.DataFrame()


# INDICATORS
def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


# STRATEGY 1
def strategy_trend_pullback(df):
    if len(df) < 55:
        return "WAIT"

    close = df["Close"]
    fast = ema(close, 20)
    slow = ema(close, 50)

    bullish = (
        fast.iloc[-1] > slow.iloc[-1]
        and close.iloc[-1] > fast.iloc[-1]
        and close.iloc[-2] <= fast.iloc[-2]
    )

    bearish = (
        fast.iloc[-1] < slow.iloc[-1]
        and close.iloc[-1] < fast.iloc[-1]
        and close.iloc[-2] >= fast.iloc[-2]
    )

    if bullish:
        return "BUY"
    if bearish:
        return "SELL"
    return "WAIT"


# STRATEGY 2
def strategy_liquidity_sweep_bos(df):
    if len(df) < 22:
        return "WAIT"

    recent = df.iloc[-21:-1]
    last = df.iloc[-1]

    prior_high = recent["High"].max()
    prior_low = recent["Low"].min()

    if (
        last["Low"] < prior_low
        and last["Close"] > prior_low
        and last["Close"] > last["Open"]
    ):
        return "BUY"

    if (
        last["High"] > prior_high
        and last["Close"] < prior_high
        and last["Close"] < last["Open"]
    ):
        return "SELL"

    return "WAIT"


# STRATEGY 3
def strategy_order_block(df):
    if len(df) < 8:
        return "WAIT"

    window = df.iloc[-6:-1]
    last = df.iloc[-1]

    avg_body = float(
        (window["Close"] - window["Open"]).abs().mean()
    )

    for i in range(len(window) - 1):
        a = window.iloc[i]
        b = window.iloc[i + 1]

        body = abs(float(b["Close"] - b["Open"]))

        if body > 1.5 * max(avg_body, 1e-9):

            if (
                a["Close"] < a["Open"]
                and b["Close"] > b["Open"]
                and last["Close"] > a["High"]
            ):
                return "BUY"

            if (
                a["Close"] > a["Open"]
                and b["Close"] < b["Open"]
                and last["Close"] < a["Low"]
            ):
                return "SELL"

    return "WAIT"


# STRATEGY 4
def strategy_fvg(df):
    if len(df) < 4:
        return "WAIT"

    a = df.iloc[-3]
    last = df.iloc[-1]

    bullish_gap = a["High"] < last["Low"]
    bearish_gap = a["Low"] > last["High"]

    if bullish_gap and last["Close"] > last["Open"]:
        return "BUY"

    if bearish_gap and last["Close"] < last["Open"]:
        return "SELL"

    return "WAIT"


STRATEGIES = {
    "Trend Pullback": strategy_trend_pullback,
    "Liquidity Sweep + BOS": strategy_liquidity_sweep_bos,
    "Order Block": strategy_order_block,
    "Fair Value Gap": strategy_fvg,
}


# SIGNAL GENERATOR
def make_signal(df):
    votes = {
        name: strategy(df)
        for name, strategy in STRATEGIES.items()
    }

    buys = sum(vote == "BUY" for vote in votes.values())
    sells = sum(vote == "SELL" for vote in votes.values())

    if buys >= 3:
        direction = "BUY"
    elif sells >= 3:
        direction = "SELL"
    else:
        direction = "NO SIGNAL"

    entry = float(df["Close"].iloc[-1])

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(14).mean().iloc[-1]

    if pd.isna(atr) or not np.isfinite(float(atr)) or atr <= 0:
        atr = float((df["High"] - df["Low"]).tail(14).mean())

    atr = float(atr)

    sl = None
    tp = None

    if direction == "BUY":
        sl = entry - 1.5 * atr
        tp = entry + 2.0 * atr

    elif direction == "SELL":
        sl = entry + 1.5 * atr
        tp = entry - 2.0 * atr

    return votes, direction, entry, sl, tp


# MARKET SCANNER
def check_market(name, ticker):
    print(f"\n--- {name} ({ticker}) ---")

    df = fetch_data(ticker)

    if df.empty or len(df) < MIN_CANDLES:
        print("DATA NOT READY: Not enough 1H candles.")
        return

    votes, direction, entry, sl, tp = make_signal(df)

    candle_time = str(df.index[-1])

    print("Latest candle:", candle_time)

    for strategy, vote in votes.items():
        print(f"{strategy}: {vote}")

    print("Decision:", direction)

    if direction == "NO SIGNAL":
        print("Fewer than 3 strategies agree.")
        return

    print(f"Entry reference: {entry:.5f}")
    print(f"Stop Loss:       {sl:.5f}")
    print(f"Take Profit:     {tp:.5f}")

    print("Confirm price and spread on Exness MT5 Demo.")

    signal_id = (direction, candle_time)

    if last_alerted.get(name) == signal_id:
        print("Telegram alert already sent for this candle.")
        return

    message = (
        f"FOREX SIGNAL BOT\n\n"
        f"Market: {name}\n"
        f"Decision: {direction}\n"
        f"Timeframe: {INTERVAL}\n"
        f"Entry: {entry:.5f}\n"
        f"Stop Loss: {sl:.5f}\n"
        f"Take Profit: {tp:.5f}\n\n"
        f"Strategy votes:\n"
        + "\n".join(
            f"{strategy}: {vote}"
            for strategy, vote in votes.items()
        )
        + "\n\nData: Yahoo Finance\n"
        "Signal only. No automatic trades."
    )

    if send_telegram(message):
        last_alerted[name] = signal_id


# MAIN PROGRAM
def main():
    print("FOREX SIGNAL BOT V1 - SIGNAL ONLY")
    print("Data source: Yahoo Finance")
    print("Not an Exness live-price feed.")
    print("No automatic orders are placed.")

    if not BOT_TOKEN or not CHAT_ID:
        print("WARNING: Telegram credentials are not configured.")

    while True:
        print("\nScan time:", datetime.now(timezone.utc).isoformat())

        for name, ticker in SYMBOLS.items():
            try:
                check_market(name, ticker)

            except Exception as exc:
                print(f"{name}: ERROR: {exc}")

        print(f"\nNext scan in {POLL_SECONDS // 60} minutes.")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
