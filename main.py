
import os
import time
import threading
import requests
import numpy as np
import pandas as pd
import yfinance as yf

from datetime import datetime, timezone


# ==========================================
# SETTINGS
# ==========================================

SYMBOLS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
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

API = f"https://api.telegram.org/bot{BOT_TOKEN}"

last_alerted = {}
alerts_enabled = True
start_time = time.time()

scan_lock = threading.Lock()


# ==========================================
# TELEGRAM FUNCTIONS
# ==========================================

def telegram_request(method, data=None, timeout=30):
    try:
        response = requests.post(
            f"{API}/{method}",
            data=data or {},
            timeout=timeout
        )
        return response.json()
    except Exception as error:
        print("Telegram error:", error)
        return {}


def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing.")
        return False

    result = telegram_request(
        "sendMessage",
        {
            "chat_id": CHAT_ID,
            "text": message
        },
        timeout=20
    )

    if result.get("ok"):
        print("Telegram message sent.")
        return True

    print("Telegram send failed:", result)
    return False


def setup_telegram_menu():
    commands = [
        {"command": "start", "description": "Open Forex Bot"},
        {"command": "signal", "description": "Scan all 29 markets"},
        {"command": "market", "description": "Analyze one market"},
        {"command": "status", "description": "Bot status"},
        {"command": "alerts", "description": "Turn alerts on or off"},
        {"command": "help", "description": "Show commands"},
    ]

    result = telegram_request(
        "setMyCommands",
        {"commands": str(commands).replace("'", '"')}
    )

    if result.get("ok"):
        print("Telegram command menu configured.")
    else:
        print("Could not configure menu:", result)


# ==========================================
# MARKET DATA
# ==========================================

def fetch_data(ticker):
    try:
        df = yf.download(
            ticker,
            period=PERIOD,
            interval=INTERVAL,
            progress=False,
            auto_adjust=False,
            threads=False
        )

        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.loc[:, ~df.columns.duplicated()]

        required = ["Open", "High", "Low", "Close"]

        if not all(col in df.columns for col in required):
            return pd.DataFrame()

        df = df.dropna(subset=required)

        if len(df) < MIN_CANDLES:
            return pd.DataFrame()

        return df

    except Exception as error:
        print(f"Data error {ticker}: {error}")
        return pd.DataFrame()


# ==========================================
# INDICATORS
# ==========================================

def calculate_indicators(df):
    df = df.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["EMA20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50, adjust=False
    ).mean()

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
# STRATEGIES
# ==========================================

def trend_pullback(df):
    c = df.iloc[-1]

    if (
        c["EMA20"] > c["EMA50"]
        and c["Close"] > c["EMA20"]
        and c["Low"] <= c["EMA20"]
        and c["RSI"] > 50
    ):
        return "BUY"

    if (
        c["EMA20"] < c["EMA50"]
        and c["Close"] < c["EMA20"]
        and c["High"] >= c["EMA20"]
        and c["RSI"] < 50
    ):
        return "SELL"

    return "WAIT"


def liquidity_sweep_bos(df):
    c = df.iloc[-1]
    previous = df.iloc[-11:-1]

    old_high = previous["High"].max()
    old_low = previous["Low"].min()

    if c["Low"] < old_low and c["Close"] > old_high:
        return "BUY"

    if c["High"] > old_high and c["Close"] < old_low:
        return "SELL"

    return "WAIT"


def order_block(df):
    c = df.iloc[-1]
    previous = df.iloc[-7:-1]

    bullish = previous[
        previous["Close"] < previous["Open"]
    ]

    bearish = previous[
        previous["Close"] > previous["Open"]
    ]

    if not bullish.empty:
        block = bullish.iloc[-1]

        if (
            c["Close"] > block["High"]
            and c["EMA20"] > c["EMA50"]
        ):
            return "BUY"

    if not bearish.empty:
        block = bearish.iloc[-1]

        if (
            c["Close"] < block["Low"]
            and c["EMA20"] < c["EMA50"]
        ):
            return "SELL"

    return "WAIT"


def fair_value_gap(df):
    c = df.iloc[-1]
    old = df.iloc[-3]

    if (
        c["Low"] > old["High"]
        and c["Close"] > c["Open"]
    ):
        return "BUY"

    if (
        c["High"] < old["Low"]
        and c["Close"] < c["Open"]
    ):
        return "SELL"

    return "WAIT"


# ==========================================
# MARKET ANALYSIS
# ==========================================

def analyze_market(name, ticker, force=False):
    print(f"\nAnalyzing {name}...")

    df = fetch_data(ticker)

    if df.empty:
        print(name, "No market data.")
        return None

    df = calculate_indicators(df)

    if len(df) < MIN_CANDLES:
        print(name, "Not enough candles.")
        return None

    strategies = {
        "Trend Pullback": trend_pullback,
        "Liquidity Sweep + BOS": liquidity_sweep_bos,
        "Order Block": order_block,
        "Fair Value Gap": fair_value_gap
    }

    votes = {}

    for strategy, function in strategies.items():
        try:
            votes[strategy] = function(df)
        except Exception as error:
            print(strategy, error)
            votes[strategy] = "WAIT"

        print(strategy, votes[strategy])

    buy_votes = list(votes.values()).count("BUY")
    sell_votes = list(votes.values()).count("SELL")

    if buy_votes >= MIN_AGREEMENT:
        direction = "BUY"
    elif sell_votes >= MIN_AGREEMENT:
        direction = "SELL"
    else:
        print(name, "NO SIGNAL")
        return None

    candle_time = str(df.index[-1])

    if not force and last_alerted.get(name) == candle_time:
        print(name, "Already alerted.")
        return None

    c = df.iloc[-1]

    entry = float(c["Close"])
    atr = float(c["ATR"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    risk = atr * ATR_SL_MULTIPLIER

    if direction == "BUY":
        sl = entry - risk
        tp = entry + risk * RISK_REWARD
    else:
        sl = entry + risk
        tp = entry - risk * RISK_REWARD

    signal = f"""
FOREX SIGNAL BOT V3

Market: {name}
Direction: {direction}

Timeframe: {INTERVAL}

Entry: {entry:.5f}
Stop Loss: {sl:.5f}
Take Profit: {tp:.5f}

BUY votes: {buy_votes}
SELL votes: {sell_votes}

STRATEGIES:
{chr(10).join(k + ': ' + v for k, v in votes.items())}

Candle: {candle_time}

Data: Yahoo Finance
Gold: GC=F futures proxy

NEWS WARNING:
Live economic calendar is not connected.
Check important news before trading.

Signal only. No automatic orders.
"""

    print(signal)

    if alerts_enabled:
        if send_telegram(signal):
            last_alerted[name] = candle_time

    return signal


# ==========================================
# SCAN ALL MARKETS
# ==========================================

def scan_all():
    if not scan_lock.acquire(blocking=False):
        send_telegram("A market scan is already running.")
        return

    try:
        send_telegram("Starting scan of all 29 markets...")

        found = 0

        for name, ticker in SYMBOLS.items():
            try:
                signal = analyze_market(name, ticker)

                if signal:
                    found += 1

            except Exception as error:
                print("Market error:", name, error)

        send_telegram(
            f"Scan completed.\n"
            f"Markets checked: {len(SYMBOLS)}\n"
            f"New signals: {found}"
        )

    finally:
        scan_lock.release()


# ==========================================
# AUTOMATIC SCANNER
# ==========================================

def automatic_scanner():
    while True:
        try:
            if scan_lock.acquire(blocking=False):
                try:
                    print("\nAutomatic market scan started.")

                    for name, ticker in SYMBOLS.items():
                        try:
                            analyze_market(name, ticker)
                        except Exception as error:
                            print(name, error)

                finally:
                    scan_lock.release()

            else:
                print("Previous scan still running.")

        except Exception as error:
            print("Scanner error:", error)

        print("Waiting for next scan...")
        time.sleep(POLL_SECONDS)


# ==========================================
# TELEGRAM COMMANDS
# ==========================================

def handle_command(text):
    global alerts_enabled

    parts = text.strip().split()
    command = parts[0].split("@")[0].lower()

    if command == "/start":
        send_telegram(
            "WELCOME TO ZAKI FOREX SIGNAL BOT\n\n"
            "Your Telegram Forex control panel is ready.\n\n"
            "/signal - Scan all 29 markets\n"
            "/market EURUSD - Analyze one market\n"
            "/status - Bot status\n"
            "/alerts on - Enable alerts\n"
            "/alerts off - Disable alerts\n"
            "/help - Show commands"
        )

    elif command == "/help":
        send_telegram(
            "FOREX BOT COMMANDS\n\n"
            "/signal\n"
            "Scan all 29 markets.\n\n"
            "/market EURUSD\n"
            "Analyze one market.\n\n"
            "/status\n"
            "Check bot status.\n\n"
            "/alerts on\n"
            "Enable alerts.\n\n"
            "/alerts off\n"
            "Disable alerts."
        )

    elif command == "/signal":
        threading.Thread(
            target=scan_all,
            daemon=True
        ).start()

    elif command == "/market":
        if len(parts) < 2:
            send_telegram(
                "Use this format:\n/market EURUSD"
            )
            return

        name = parts[1].upper()

        if name not in SYMBOLS:
            send_telegram(
                "Market not found.\n"
                "Use /help to see commands."
            )
            return

        send_telegram(f"Analyzing {name}...")

        def single_market_scan():
            if not scan_lock.acquire(blocking=False):
                send_telegram("Another scan is running. Try again shortly.")
                return

            try:
                signal = analyze_market(
                    name,
                    SYMBOLS[name],
                    force=True
                )

                if not signal:
                    send_telegram(
                        f"{name}: NO SIGNAL at this time."
                    )

            finally:
                scan_lock.release()

        threading.Thread(
            target=single_market_scan,
            daemon=True
        ).start()

    elif command == "/status":
        uptime = int(time.time() - start_time)
        hours = uptime // 3600
        minutes = (uptime % 3600) // 60

        send_telegram(
            "FOREX BOT STATUS\n\n"
            "Status: RUNNING\n"
            f"Markets: {len(SYMBOLS)}\n"
            f"Timeframe: {INTERVAL}\n"
            f"Alerts: {'ON' if alerts_enabled else 'OFF'}\n"
            f"Uptime: {hours}h {minutes}m\n"
            "Data: Yahoo Finance"
        )

    elif command == "/alerts":
        if len(parts) < 2:
            send_telegram(
                f"Alerts are {'ON' if alerts_enabled else 'OFF'}.\n"
                "Use /alerts on or /alerts off."
            )
            return

        option = parts[1].lower()

        if option == "on":
            alerts_enabled = True
            send_telegram("Forex alerts enabled.")

        elif option == "off":
            alerts_enabled = False
            send_telegram("Forex alerts disabled.")

        else:
            send_telegram("Use /alerts on or /alerts off.")

    else:
        send_telegram("Unknown command. Use /help.")


# ==========================================
# TELEGRAM LISTENER
# ==========================================

def telegram_listener():
    offset = None

    print("Telegram listener started.")

    while True:
        try:
            params = {
                "timeout": 25,
                "allowed_updates": '["message"]'
            }

            if offset is not None:
                params["offset"] = offset

            response = requests.get(
                f"{API}/getUpdates",
                params=params,
                timeout=35
            )

            result = response.json()

            if not result.get("ok"):
                print("Telegram polling error:", result)
                time.sleep(5)
                continue

            for update in result.get("result", []):
                offset = update["update_id"] + 1

                message = update.get("message", {})
                chat = message.get("chat", {})
                chat_id = str(chat.get("id", ""))

                if chat_id != str(CHAT_ID):
                    continue

                message_text = message.get("text", "")

                if message_text.startswith("/"):
                    handle_command(message_text)

        except Exception as error:
            print("Telegram listener error:", error)
            time.sleep(5)


# ==========================================
# START BOT
# ==========================================

def main():
    print("=" * 45)
    print("ZAKI FOREX SIGNAL BOT V3")
    print("28 FOREX PAIRS + GOLD")
    print("TELEGRAM CONTROL PANEL")
    print("=" * 45)

    if not BOT_TOKEN or not CHAT_ID:
        print("ERROR: Telegram credentials are missing.")
        return

    info = telegram_request("getMe")

    if not info.get("ok"):
        print("Telegram token verification failed.")
        return

    print("Connected to:", info["result"]["username"])

    setup_telegram_menu()

    send_telegram(
        "ZAKI FOREX SIGNAL BOT V3 IS ONLINE\n\n"
        "29 markets loaded.\n"
        "Telegram control panel ready.\n\n"
        "Send /help to see commands."
    )

    scanner = threading.Thread(
        target=automatic_scanner,
        daemon=True
    )

    scanner.start()

    telegram_listener()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Bot stopped.")
