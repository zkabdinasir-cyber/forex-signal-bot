
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
import requests


# ==========================================
# FOREX SIGNAL BOT V2
# ==========================================

SYMBOLS = {
    # MAJOR PAIRS
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",

    # EUR CROSS PAIRS
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "EURCHF": "EURCHF=X",
    "EURCAD": "EURCAD=X",
    "EURAUD": "EURAUD=X",
    "EURNZD": "EURNZD=X",

    # GBP CROSS PAIRS
    "GBPJPY": "GBPJPY=X",
    "GBPCHF": "GBPCHF=X",
    "GBPCAD": "GBPCAD=X",
    "GBPAUD": "GBPAUD=X",
    "GBPNZD": "GBPNZD=X",

    # AUD CROSS PAIRS
    "AUDJPY": "AUDJPY=X",
    "AUDNZD": "AUDNZD=X",
    "AUDCAD": "AUDCAD=X",
    "AUDCHF": "AUDCHF=X",

    # NZD CROSS PAIRS
    "NZDJPY": "NZDJPY=X",
    "NZDCAD": "NZDCAD=X",
    "NZDCHF": "NZDCHF=X",

    # CAD AND CHF CROSS PAIRS
    "CADJPY": "CADJPY=X",
    "CADCHF": "CADCHF=X",
    "CHFJPY": "CHFJPY=X",

    # GOLD FUTURES PROXY
    "GOLD": "GC=F",
}

INTERVAL = "1h"
PERIOD = "1mo"
POLL_SECONDS = 900
MIN_CANDLES = 60

MIN_AGREEMENT = 3
ATR_SL_MULTIPLIER = 1.5
RISK_REWARD = 2.0

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

last_alerted = {}


# ==========================================
# TELEGRAM
# ==========================================

def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials are missing.")
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        response = requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=20
        )

        result = response.json()

        if not result.get("ok"):
            print("Telegram error:", result)
            return False

        print("Telegram message sent.")
        return True

    except Exception as error:
        print("Telegram connection error:", error)
        return False


# ==========================================
# MARKET DATA
# ==========================================

def fetch_data(ticker):
    try:
        data = yf.download(
            ticker,
            period=PERIOD,
            interval=INTERVAL,
            progress=False,
            auto_adjust=False,
            threads=False
        )

        if data is None or data.empty:
            return pd.DataFrame()

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.loc[:, ~data.columns.duplicated()]

        required = ["Open", "High", "Low", "Close"]

        if not all(column in data.columns for column in required):
            return pd.DataFrame()

        data = data.dropna(subset=required)

        if len(data) < MIN_CANDLES:
            return pd.DataFrame()

        return data

    except Exception as error:
        print(f"Data error for {ticker}: {error}")
        return pd.DataFrame()


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(df):
    df = df.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    return df.dropna()


# ==========================================
# STRATEGY 1: TREND PULLBACK
# ==========================================

def trend_pullback(df):
    current = df.iloc[-1]

    if (
        current["EMA20"] > current["EMA50"]
        and current["Close"] > current["EMA20"]
        and current["Low"] <= current["EMA20"]
        and current["RSI"] > 50
    ):
        return "BUY"

    if (
        current["EMA20"] < current["EMA50"]
        and current["Close"] < current["EMA20"]
        and current["High"] >= current["EMA20"]
        and current["RSI"] < 50
    ):
        return "SELL"

    return "WAIT"


# ==========================================
# STRATEGY 2: LIQUIDITY SWEEP + BOS
# ==========================================

def liquidity_sweep_bos(df):
    current = df.iloc[-1]
    previous = df.iloc[-11:-1]

    previous_high = previous["High"].max()
    previous_low = previous["Low"].min()

    if (
        current["Low"] < previous_low
        and current["Close"] > previous_high
    ):
        return "BUY"

    if (
        current["High"] > previous_high
        and current["Close"] < previous_low
    ):
        return "SELL"

    return "WAIT"


# ==========================================
# STRATEGY 3: ORDER BLOCK
# ==========================================

def order_block(df):
    current = df.iloc[-1]
    previous = df.iloc[-7:-1]

    bullish_blocks = previous[
        previous["Close"] < previous["Open"]
    ]

    bearish_blocks = previous[
        previous["Close"] > previous["Open"]
    ]

    if not bullish_blocks.empty:
        block = bullish_blocks.iloc[-1]

        if (
            current["Close"] > block["High"]
            and current["EMA20"] > current["EMA50"]
        ):
            return "BUY"

    if not bearish_blocks.empty:
        block = bearish_blocks.iloc[-1]

        if (
            current["Close"] < block["Low"]
            and current["EMA20"] < current["EMA50"]
        ):
            return "SELL"

    return "WAIT"


# ==========================================
# STRATEGY 4: FAIR VALUE GAP
# ==========================================

def fair_value_gap(df):
    current = df.iloc[-1]
    two_candles_ago = df.iloc[-3]

    bullish_gap = (
        current["Low"] > two_candles_ago["High"]
    )

    bearish_gap = (
        current["High"] < two_candles_ago["Low"]
    )

    if (
        bullish_gap
        and current["Close"] > current["Open"]
    ):
        return "BUY"

    if (
        bearish_gap
        and current["Close"] < current["Open"]
    ):
        return "SELL"

    return "WAIT"


# ==========================================
# RUN ALL STRATEGIES
# ==========================================

def analyze_market(name, ticker):
    print(f"\n--- {name} ({ticker}) ---")

    df = fetch_data(ticker)

    if df.empty:
        print("No sufficient market data.")
        return

    df = calculate_indicators(df)

    if len(df) < MIN_CANDLES:
        print("Not enough candles after indicators.")
        return

    strategies = {
        "Trend Pullback": trend_pullback,
        "Liquidity Sweep + BOS": liquidity_sweep_bos,
        "Order Block": order_block,
        "Fair Value Gap": fair_value_gap
    }

    votes = {}

    for strategy_name, strategy_function in strategies.items():
        try:
            vote = strategy_function(df)
        except Exception as error:
            print(f"{strategy_name} error: {error}")
            vote = "WAIT"

        votes[strategy_name] = vote
        print(f"{strategy_name}: {vote}")

    buy_votes = list(votes.values()).count("BUY")
    sell_votes = list(votes.values()).count("SELL")

    if buy_votes >= MIN_AGREEMENT:
        direction = "BUY"
    elif sell_votes >= MIN_AGREEMENT:
        direction = "SELL"
    else:
        direction = "NO SIGNAL"

    print("Decision:", direction)

    if direction == "NO SIGNAL":
        print("Fewer than 3 strategies agree.")
        return

    current = df.iloc[-1]
    candle_time = str(df.index[-1])

    if last_alerted.get(name) == candle_time:
        print("Signal already sent for this candle.")
        return

    entry = float(current["Close"])
    atr = float(current["ATR"])

    if not np.isfinite(atr) or atr <= 0:
        print("Invalid ATR.")
        return

    risk = atr * ATR_SL_MULTIPLIER

    if direction == "BUY":
        stop_loss = entry - risk
        take_profit = entry + (risk * RISK_REWARD)
    else:
        stop_loss = entry + risk
        take_profit = entry - (risk * RISK_REWARD)

    signal = f"""
FOREX SIGNAL BOT V2

Market: {name}
Direction: {direction}

Timeframe: {INTERVAL}
Entry: {entry:.5f}
Stop Loss: {stop_loss:.5f}
Take Profit: {take_profit:.5f}

BUY votes: {buy_votes}
SELL votes: {sell_votes}

Strategies:
{chr(10).join(f"{key}: {value}" for key, value in votes.items())}

Candle: {candle_time}

Data: Yahoo Finance
Gold: GC=F futures proxy

NEWS WARNING:
Live economic calendar is not connected.
Check high-impact news before trading.

Signal only. No automatic orders.
"""

    print(signal)

    if send_telegram(signal):
        last_alerted[name] = candle_time


# ==========================================
# MAIN BOT
# ==========================================

def run_bot():
    print("=" * 45)
    print("FOREX SIGNAL BOT V2")
    print("29 MARKETS")
    print("28 Forex pairs + Gold")
    print("Signal only. No automatic trading.")
    print("Data source: Yahoo Finance")
    print("=" * 45)

    if not BOT_TOKEN or not CHAT_ID:
        print("WARNING: Telegram credentials are not configured.")

    while True:
        scan_start = time.time()

        print("\nScan time:", datetime.now(timezone.utc).isoformat())

        for name, ticker in SYMBOLS.items():
            try:
                analyze_market(name, ticker)
            except Exception as error:
                print(f"Market error {name}: {error}")
                continue

        elapsed = time.time() - scan_start
        wait_time = max(0, POLL_SECONDS - elapsed)

        print(f"\nScan completed in {elapsed:.1f} seconds.")
        print(f"Next scan in {wait_time:.1f} seconds.")

        time.sleep(wait_time)


# ==========================================
# START
# ==========================================

if __name__ == "__main__":
    try:
        run_bot()
    except KeyboardInterrupt:
        print("\nBot stopped by user.")
