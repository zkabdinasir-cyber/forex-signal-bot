import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
import requests
# Prototype only: Yahoo Finance data is not an Exness live-price feed.
# Instruments: GBPUSD, USDJPY, and Gold Futures (GC=F as a proxy for XAUUSD).
SYMBOLS = {
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "GOLD_PROXY": "GC=F",
}
INTERVAL = "1h"
PERIOD = "1mo"
POLL_SECONDS = 900  # 15 minutes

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

        if data is None or data.empty:
            print(f"No data received for {ticker}")
            return pd.DataFrame()

        return data.dropna()

    except Exception as e:
        print(f"Download error {ticker}: {e}")
        return pd.DataFrame()
def send_telegram(message):
    from telegram_config import BOT_TOKEN, CHAT_ID

    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram not configured")
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": message},
            timeout=15
        )
    except Exception as exc:
        print("Telegram error:", exc)
    # yfinance may return MultiIndex columns even for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.rename(columns=str.title)
    needed = ["Open", "High", "Low", "Close"]
    if not all(col in data.columns for col in needed):
        return pd.DataFrame()

    data = data[needed].dropna().copy()
    return data


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def strategy_trend_pullback(df):
    c = df["Close"]
    fast, slow = ema(c, 20), ema(c, 50)
    if len(df) < 55:
        return "WAIT"
    bullish = fast.iloc[-1] > slow.iloc[-1] and c.iloc[-1] > fast.iloc[-1] and c.iloc[-2] <= fast.iloc[-2]
    bearish = fast.iloc[-1] < slow.iloc[-1] and c.iloc[-1] < fast.iloc[-1] and c.iloc[-2] >= fast.iloc[-2]
    return "BUY" if bullish else "SELL" if bearish else "WAIT"


def strategy_liquidity_sweep_bos(df):
    if len(df) < 22:
        return "WAIT"
    recent = df.iloc[-21:-1]
    last = df.iloc[-1]
    prior_high = recent["High"].max()
    prior_low = recent["Low"].min()
    # Sweep beyond a prior extreme, then close back through it.
    if last["Low"] < prior_low and last["Close"] > prior_low and last["Close"] > last["Open"]:
        return "BUY"
    if last["High"] > prior_high and last["Close"] < prior_high and last["Close"] < last["Open"]:
        return "SELL"
    return "WAIT"


def strategy_order_block(df):
    if len(df) < 8:
        return "WAIT"
    window = df.iloc[-6:-1]
    last = df.iloc[-1]
    # Simplified proxy: last opposite candle before a strong 3-candle displacement.
    for i in range(len(window) - 1):
        a, b = window.iloc[i], window.iloc[i + 1]
        body = abs(b["Close"] - b["Open"])
        avg_body = (window["Close"] - window["Open"]).abs().mean()
        if body > 1.5 * max(avg_body, 1e-9):
            if a["Close"] < a["Open"] and b["Close"] > b["Open"] and last["Close"] > a["High"]:
                return "BUY"
            if a["Close"] > a["Open"] and b["Close"] < b["Open"] and last["Close"] < a["Low"]:
                return "SELL"
    return "WAIT"


def strategy_fvg(df):
    if len(df) < 4:
        return "WAIT"
    a = df.iloc[-3]
    c = df.iloc[-1]
    # Three-candle fair value gap, with price returning into the gap.
    bullish_gap = a["High"] < c["Low"]
    bearish_gap = a["Low"] > c["High"]
    last = df.iloc[-1]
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


def make_signal(df):
    votes = {name: fn(df) for name, fn in STRATEGIES.items()}
    buys = sum(v == "BUY" for v in votes.values())
    sells = sum(v == "SELL" for v in votes.values())

    if buys >= 3:
        direction = "BUY"
    elif sells >= 3:
        direction = "SELL"
    else:
        direction = "NO SIGNAL"

    entry = float(df["Close"].iloc[-1])
    # Basic ATR-based illustrative stop/target. Not a guarantee or broker quote.
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        atr = float((df["High"] - df["Low"]).tail(14).mean())

    sl = tp = None
    if direction == "BUY":
        sl, tp = entry - 1.5 * atr, entry + 2.0 * atr
    elif direction == "SELL":
        sl, tp = entry + 1.5 * atr, entry - 2.0 * atr

    return votes, direction, entry, sl, tp


def check_market(name, ticker):
    print(f"\n--- {name} ({ticker}) ---")
    df = fetch_data(ticker)
    if df.empty or len(df) < 60:
        print("DATA NOT READY: Yahoo did not return enough 1H candles.")
        return

    votes, direction, entry, sl, tp = make_signal(df)
    print("Latest candle:", df.index[-1])
    for strategy, vote in votes.items():
        print(f"{strategy}: {vote}")
    print("Decision:", direction)

    if direction != "NO SIGNAL":
        print(f"Entry reference: {entry:.5f}")
        print(f"Stop Loss:       {sl:.5f}")
        print(f"Take Profit:     {tp:.5f}")
        print("Reminder: confirm spread and price on Exness MT5 Demo.")
    else:
        print("Fewer than 3 of 4 strategies agree. No trade signal.")


def main():
    print("FOREX SIGNAL BOT V1 - SIGNAL ONLY")
    print("Data source: Yahoo Finance. Not an Exness live feed.")
    print("No automatic orders are placed.")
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
    
