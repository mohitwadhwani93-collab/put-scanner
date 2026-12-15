import calendar
from datetime import datetime, timedelta, timezone
import os
import requests
import pandas as pd
import yfinance as yf

# Liquid NSE F&O universe (add or remove symbols as needed)
FNO_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "SBIN",
    "LT", "ITC", "AXISBANK", "KOTAKBANK", "BAJFINANCE", "HINDUNILVR", "MARUTI",
    "SUNPHARMA", "TITAN", "TATAMOTORS", "NTPC", "POWERGRID", "ONGC", "COALINDIA",
    "ADANIENT", "ADANIPORTS", "ADANIENSOL", "ADANIGREEN", "TATASTEEL", "JSWSTEEL",
    "HINDALCO", "VEDL", "SAIL", "NATIONALUM", "NMDC", "HINDZINC", "TATAPOWER",
    "ASHOKLEY", "BAJAJ-AUTO", "HYUNDAI", "M&M", "EICHERMOT", "TVSMOTOR",
    "HCLTECH", "WIPRO", "TECHM", "LTIM", "TATAELXSI", "OFSS", "PAYTM",
    "DRREDDY", "CIPLA", "ALKEM", "LAURUSLABS", "DIVISLAB", "AUROPHARMA",
    "ASTRAL", "POLYCAB", "KEI", "HAVELLS", "DIXON", "CGPOWER", "CUMMINSIND",
    "WAAREEENER", "PREMIERENE", "PGEL", "JIOFIN", "SHRIRAMFIN", "SBICARD",
    "MUTHOOTFIN", "MANAPPURAM", "PNBHOUSING", "LICHSGFIN", "PFC", "RECLTD",
    "IRFC", "RVNL", "NBCC", "CONCOR", "COCHINSHIP", "BEL", "HAL", "BHEL",
    "VBL", "UNITDSPR", "TRENT", "PAGEIND", "PIIND", "UPL", "APLAPOLLO",
    "AMBUJACEM", "ULTRACEMCO", "GRASIM", "INDUSTOWER", "INDIGO", "BSE", "MCX",
]


def get_expiry_month(min_dte: int = 15) -> str:
    ist = timezone(timedelta(hours=5, minutes=30))
    today = datetime.now(ist).date()
    year, month = today.year, today.month
    last_day = calendar.monthrange(year, month)[1]
    expiry = datetime(year, month, last_day).date()
    while expiry.weekday() != 1:  # Tuesday (NSE monthly F&O expiry)
        expiry -= timedelta(days=1)
    if (expiry - today).days >= min_dte:
        return expiry.strftime("%b").upper()
    next_month = 1 if month == 12 else month + 1
    next_year = year + 1 if month == 12 else year
    return datetime(next_year, next_month, 1).strftime("%b").upper()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def suggest_put_strike(price: float) -> int:
    if price < 100:
        step = 2.5
    elif price < 300:
        step = 5
    elif price < 600:
        step = 10
    elif price < 1500:
        step = 20
    elif price < 3000:
        step = 50
    else:
        step = 100
    # Slightly ITM or ATM PUT (round up to nearest strike step)
    return int(round((price + step * 0.25) / step) * step)


def evaluate_stock(symbol: str) -> dict | None:
    try:
        df = yf.download(f"{symbol}.NS", period="3mo", interval="1d", progress=False, auto_adjust=True)
        if df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        open_p = df["Open"]
        vol = df["Volume"]

        ema20 = close.ewm(span=20, adjust=False).mean()
        rsi14 = compute_rsi(close, 14)
        avg_vol20 = vol.rolling(20).mean()

        curr_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        curr_open = float(open_p.iloc[-1])
        curr_vol = float(vol.iloc[-1])
        curr_ema20 = float(ema20.iloc[-1])
        curr_rsi = float(rsi14.iloc[-1])
        curr_avg_vol = float(avg_vol20.iloc[-1])

        # Prior 10 trading days (excluding today's forming/latest bar)
        high_10 = float(high.iloc[-11:-1].max())
        low_10 = float(low.iloc[-11:-1].min())
        if low_10 <= 0 or curr_avg_vol <= 0:
            return None

        range_pct = ((high_10 - low_10) / low_10) * 100.0
        pct_chg = ((curr_close - prev_close) / prev_close) * 100.0
        vol_ratio = curr_vol / curr_avg_vol
        dist_to_ema_pct = ((curr_close - curr_ema20) / curr_close) * 100.0

        # Core Mohit Positional PUT Rules (Resistance Base Rejection)
        if not (
            curr_close > curr_ema20
            and 52.0 <= curr_rsi <= 70.0
            and range_pct <= 10.0
            and curr_close <= high_10
        ):
            return None

        # Risk:Reward calculation (Entry = curr_close, SL = 0.5% above 10-day high, Target = Daily 20 EMA)
        sl_price = round(high_10 * 1.005, 2)
        target_price = round(curr_ema20, 2)
        risk = sl_price - curr_close
        reward = curr_close - target_price
        if risk <= 0 or reward <= 0:
            return None
        rr_ratio = reward / risk

        # Estimated Option Premium Move (~0.55 Delta for ATM / 1-2 ITM PUT)
        opt_sl_move = round(risk * 0.55, 2)
        opt_tgt_move = round(reward * 0.55, 2)

        # Conviction Score (0-100) to automatically pick the BEST trade
        score = 0
        # 1. Red rejection candle (max 30 pts)
        if curr_close < curr_open and pct_chg < 0:
            score += 30
        elif pct_chg < 0 or curr_close < curr_open:
            score += 15

        # 2. Selling volume expansion (max 25 pts)
        if vol_ratio >= 1.5:
            score += 25
        elif vol_ratio >= 1.2:
            score += 18
        elif vol_ratio >= 0.9:
            score += 10

        # 3. Mean-reversion room & Risk:Reward (max 25 pts)
        if rr_ratio >= 1.8 and dist_to_ema_pct >= 2.0:
            score += 25
        elif rr_ratio >= 1.2 and dist_to_ema_pct >= 1.5:
            score += 16
        elif dist_to_ema_pct >= 1.0:
            score += 8

        # 4. Tightness of 10-day ceiling box (max 20 pts)
        if range_pct <= 5.0:
            score += 20
        elif range_pct <= 7.5:
            score += 14
        else:
            score += 8

        return {
            "symbol": symbol,
            "close": round(curr_close, 2),
            "pct_chg": round(pct_chg, 2),
            "rsi": round(curr_rsi, 1),
            "vol_ratio": round(vol_ratio, 2),
            "range_pct": round(range_pct, 1),
            "sl": sl_price,
            "target": target_price,
            "opt_sl_move": opt_sl_move,
            "opt_tgt_move": opt_tgt_move,
            "rr": round(rr_ratio, 2),
            "put_strike": suggest_put_strike(curr_close),
            "score": score,
        }
    except Exception:
        return None


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(message)
        return
    url = f"[https://api.telegram.org/bot](https://api.telegram.org/bot){token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=20)
    resp.raise_for_status()


def main() -> None:
    expiry_month = get_expiry_month()
    matches = []
    for sym in FNO_SYMBOLS:
        res = evaluate_stock(sym)
        if res:
            matches.append(res)

    matches.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)

    if not matches:
        send_telegram(
            "📊 *Mohit Positional Setup (PUT Scan)*\n\n"
            "Aaj koi high-conviction PUT Resistance Base Rejection setup match nahi hua. No trade day!"
        )
        return

    top_picks = matches[:2]
    lines = ["🎯 *Mohit Positional Setup — Best PUT Trades*\n"]

    for idx, m in enumerate(top_picks, 1):
        badge = "🥇 BEST PICK" if idx == 1 else "🥈 RUNNER-UP"
        lines.append(
            f"{badge}: *{m['symbol']} {expiry_month} {m['put_strike']} PE*\n"
            f"• Spot Entry: ₹{m['close']} ({m['pct_chg']:+}%)\n"
            f"• Stop-Loss (Resistance): ₹{m['sl']}\n"
            f"• Target (20 EMA): ₹{m['target']}\n"
            f"• Est. Option Move (~0.55Δ): SL -₹{m['opt_sl_move']} | Target +₹{m['opt_tgt_move']}\n"
            f"• R:R = 1:{m['rr']} | Vol: {m['vol_ratio']}x | RSI: {m['rsi']} | Score: {m['score']}/100\n"
        )

    if len(matches) > 2:
        others = ", ".join(f"{m['symbol']} ({m['score']})" for m in matches[2:6])
        lines.append(f"📋 *Other Watchlist Matches ({len(matches)-2}):* {others}\n")

    lines.append(
        "⚠️ *Entry Checklist:* Check no upcoming earnings, pick 15–20+ DTE (tight spread), max 1–2% risk."
    )

    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
