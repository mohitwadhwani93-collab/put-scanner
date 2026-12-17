import calendar
from datetime import datetime, timedelta, timezone
import os
import requests
import pandas as pd
import yfinance as yf

# Full liquid NSE F&O universe (226 symbols)
FNO_SYMBOLS = sorted(set([
    "ABB", "ABCAPITAL", "ABFRL", "ACC", "ADANIENSOL", "ADANIENT", "ADANIGREEN", "ADANIPORTS",
    "ALKEM", "AMBER", "AMBUJACEM", "ANGELONE", "APLAPOLLO", "APOLLOHOSP", "ASHOKLEY", "ASIANPAINT",
    "ASTRAL", "ATUL", "AUBANK", "AUROPHARMA", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE",
    "BANDHANBNK", "BANKBARODA", "BDL", "BEL", "BERGEPAINT", "BHARATFORG", "BHARTIARTL", "BHEL",
    "BIOCON", "BLUESTARCO", "BOSCHLTD", "BPCL", "BRITANNIA", "BSE", "CAMS", "CANBK",
    "CDSL", "CESC", "CGPOWER", "CHAMBLFERT", "CHOLAFIN", "CIPLA", "COALINDIA", "COCHINSHIP",
    "COFORGE", "COLPAL", "CONCOR", "COROMANDEL", "CROMPTON", "CUMMINSIND", "CYIENT", "DABUR",
    "DALBHARAT", "DEEPAKNTR", "DELHIVERY", "DEVYANI", "DIVISLAB", "DIXON", "DLF", "DMART",
    "DRREDDY", "EICHERMOT", "ESCORTS", "ETERNAL", "EXIDEIND", "FEDERALBNK", "FORTIS", "GAIL",
    "GLENMARK", "GMRAIRPORT", "GODREJCP", "GODREJPROP", "GRANULES", "GRASIM", "GRSE", "GUJGASLTD",
    "HAL", "HAVELLS", "HCLTECH", "HDFCAMC", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO",
    "HINDPETRO", "HINDUNILVR", "HINDZINC", "HUDCO", "HYUNDAI", "ICICIBANK", "ICICIGI", "ICICIPRULI",
    "IDFCFIRSTB", "IEX", "IGL", "INDHOTEL", "INDIANB", "INDIGO", "INDUSINDBK", "INDUSTOWER",
    "INFY", "INOXWIND", "IOC", "IRCTC", "IREDA", "IRFC", "ITC", "JINDALSTEL",
    "JIOFIN", "JKCEMENT", "JSWENERGY", "JSWSTEEL", "JUBLFOOD", "KALYANKJIL", "KAYNES", "KEI",
    "KFINTECH", "KOTAKBANK", "KPITTECH", "LALPATHLAB", "LAURUSLABS", "LICHSGFIN", "LICI", "LODHA",
    "LT", "LTF", "LTTS", "LUPIN", "M&M", "M&MFIN", "MANAPPURAM", "MANKIND",
    "MARICO", "MARUTI", "MAXHEALTH", "MAZDOCK", "MCX", "MFSL", "MGL", "MOTHERSON",
    "MPHASIS", "MUTHOOTFIN", "NATIONALUM", "NAUKRI", "NAVINFLUOR", "NBCC", "NCC", "NESTLEIND",
    "NHPC", "NMDC", "NTPC", "NYKAA", "OBEROIRLTY", "OFSS", "OIL", "ONGC",
    "PAGEIND", "PATANJALI", "PAYTM", "PERSISTENT", "PETRONET", "PFC", "PGEL", "PHOENIXLTD",
    "PIDILITIND", "PIIND", "PNB", "PNBHOUSING", "POLICYBZR", "POLYCAB", "POWERGRID", "PREMIERENE",
    "PRESTIGE", "RADICO", "RBLBANK", "RECLTD", "RELIANCE", "RVNL", "SAIL", "SBICARD",
    "SBILIFE", "SBIN", "SHREECEM", "SHRIRAMFIN", "SIEMENS", "SJVN", "SOLARINDS", "SONACOMS",
    "SRF", "SUNPHARMA", "SUPREMEIND", "SUZLON", "SWIGGY", "SYNGENE", "TATACHEM", "TATACOMM",
    "TATACONSUM", "TATAELXSI", "TATAPOWER", "TATASTEEL", "TCS", "TECHM", "THERMAX", "TIINDIA",
    "TITAN", "TORNTPHARM", "TORNTPOWER", "TRENT", "TVSMOTOR", "UBL", "ULTRACEMCO", "UNIONBANK",
    "UNITDSPR", "UNOMINDA", "UPL", "VBL", "VEDL", "VOLTAS", "WAAREEENER", "WIPRO",
    "YESBANK", "ZYDUSLIFE",
]))

IST = timezone(timedelta(hours=5, minutes=30))


def get_expiry_month(min_dte: int = 15) -> str:
    today = datetime.now(IST).date()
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


def has_upcoming_earnings(symbol: str, days_ahead: int = 14) -> bool:
    try:
        cal = yf.Ticker(f"{symbol}.NS").calendar
        if not cal or not isinstance(cal, dict):
            return False
        dates = cal.get("Earnings Date")
        if not dates:
            return False
        if not isinstance(dates, (list, tuple)):
            dates = [dates]
        today = datetime.now(IST).date()
        cutoff = today + timedelta(days=days_ahead)
        for d in dates:
            if hasattr(d, "date"):
                d = d.date()
            if today <= d <= cutoff:
                return True
        return False
    except Exception:
        return False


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
    return int(round((price + step * 0.25) / step) * step)


def evaluate_stock(symbol: str) -> tuple[str, dict | str | None]:
    try:
        df = yf.download(f"{symbol}.NS", period="6mo", interval="1d", progress=False, auto_adjust=True)
        if df.empty or len(df) < 35:
            return "error", None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        now_ist = datetime.now(IST)
        today_date = now_ist.date()
        last_bar_date = df.index[-1].date()

        in_market_hours = (
            (now_ist.hour == 9 and now_ist.minute >= 15)
            or (10 <= now_ist.hour < 15)
            or (now_ist.hour == 15 and now_ist.minute < 25)
        )
        use_morning_gap_filter = in_market_hours and (last_bar_date == today_date)

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        open_p = df["Open"]
        vol = df["Volume"]

        ema20 = close.ewm(span=20, adjust=False).mean()
        rsi14 = compute_rsi(close, 14)
        avg_vol20 = vol.rolling(20).mean()

        if use_morning_gap_filter:
            setup_idx = -2
            prev_idx = -3
            high_10 = float(high.iloc[-12:-2].max())
            low_10 = float(low.iloc[-12:-2].min())
            entry_price = float(close.iloc[-1])
            today_open = float(open_p.iloc[-1])
            today_high = float(high.iloc[-1])
        else:
            setup_idx = -1
            prev_idx = -2
            high_10 = float(high.iloc[-11:-1].max())
            low_10 = float(low.iloc[-11:-1].min())
            entry_price = float(close.iloc[-1])
            today_open = float(open_p.iloc[-1])
            today_high = float(high.iloc[-1])

        setup_close = float(close.iloc[setup_idx])
        setup_prev_close = float(close.iloc[prev_idx])
        setup_open = float(open_p.iloc[setup_idx])
        setup_high = float(high.iloc[setup_idx])
        setup_low = float(low.iloc[setup_idx])
        setup_vol = float(vol.iloc[setup_idx])
        setup_ema20 = float(ema20.iloc[setup_idx])
        setup_rsi = float(rsi14.iloc[setup_idx])
        setup_avg_vol = float(avg_vol20.iloc[setup_idx])

        candle_range = setup_high - setup_low
        if low_10 <= 0 or setup_avg_vol <= 0 or candle_range <= 0:
            return "skip", None

        range_pct = ((high_10 - low_10) / low_10) * 100.0
        pct_chg = ((setup_close - setup_prev_close) / setup_prev_close) * 100.0
        vol_ratio = setup_vol / setup_avg_vol

        upper_wick = setup_high - max(setup_open, setup_close)
        upper_wick_pct = (upper_wick / candle_range) * 100.0
        clv = (setup_close - setup_low) / candle_range

        if not (
            setup_close > setup_ema20
            and 52.0 <= setup_rsi <= 70.0
            and range_pct <= 11.5
            and setup_close <= high_10
        ):
            return "skip", None

        is_red_rejection = (
            (setup_close < setup_open)
            and (pct_chg <= -0.30)
            and (vol_ratio >= 1.0)
            and (clv <= 0.50 or upper_wick_pct >= 30.0)
        )
        is_wick_rejection = (
            (upper_wick_pct >= 40.0)
            and (clv <= 0.45)
            and (vol_ratio >= 1.2)
        )
        if not (is_red_rejection or is_wick_rejection):
            return "skip", None

        resistance_ceiling = max(high_10, setup_high)
        sl_price = round(resistance_ceiling * 1.005, 2)
        target_ema = round(setup_ema20, 2)

        if use_morning_gap_filter:
            if today_high >= sl_price or today_open >= sl_price or entry_price >= sl_price:
                return "rejected", f"{symbol} (SL {sl_price} hit intraday)"
            if entry_price <= target_ema:
                return "rejected", f"{symbol} (already hit 20 EMA)"
            if entry_price > setup_close * 1.001:
                return "rejected", f"{symbol} (+{((entry_price - setup_close) / setup_close) * 100:.2f}% above close)"

        risk = sl_price - entry_price
        reward = entry_price - target_ema
        if risk <= 0 or reward <= 0:
            if use_morning_gap_filter:
                return "rejected", f"{symbol} (invalid R:R)"
            return "skip", None

        rr_ratio = reward / risk
        min_rr = 1.0 if use_morning_gap_filter else 1.2
        if rr_ratio < min_rr:
            if use_morning_gap_filter:
                return "rejected", f"{symbol} (R:R 1:{rr_ratio:.2f} < 1:1.0)"
            return "skip", None

        dist_to_ema_pct = ((entry_price - target_ema) / entry_price) * 100.0
        t1_price = round(entry_price - 1.5 * risk, 2)
        opt_sl_move = round(risk * 0.55, 2)
        opt_t1_move = round((1.5 * risk) * 0.55, 2)
        opt_tgt_move = round(reward * 0.55, 2)

        score = 0
        if is_red_rejection:
            score += 30 if (pct_chg <= -0.55 and clv <= 0.40) else 22
        else:
            score += 24

        if vol_ratio >= 1.8:
            score += 25
        elif vol_ratio >= 1.3:
            score += 18
        elif vol_ratio >= 1.0:
            score += 12

        if rr_ratio >= 1.8 and dist_to_ema_pct >= 2.0:
            score += 25
        elif rr_ratio >= 1.2 and dist_to_ema_pct >= 1.5:
            score += 17
        elif dist_to_ema_pct >= 1.0:
            score += 10

        if range_pct <= 5.5:
            score += 20
        elif range_pct <= 8.5:
            score += 14
        else:
            score += 8

        if score < 60:
            if use_morning_gap_filter:
                return "rejected", f"{symbol} (Score {score} < 60)"
            return "skip", None

        gap_pct = round(((entry_price - setup_close) / setup_close) * 100.0, 2) if use_morning_gap_filter else 0.0
        setup_type = "Red Rejection" if is_red_rejection else "Wick Rejection"

        return "ok", {
            "symbol": symbol,
            "close": round(entry_price, 2),
            "pct_chg": round(pct_chg, 2),
            "gap_pct": gap_pct,
            "morning_mode": use_morning_gap_filter,
            "setup_type": setup_type,
            "wick_pct": round(upper_wick_pct, 0),
            "rsi": round(setup_rsi, 1),
            "vol_ratio": round(vol_ratio, 2),
            "range_pct": round(range_pct, 1),
            "sl": sl_price,
            "t1": t1_price,
            "target": target_ema,
            "opt_sl_move": opt_sl_move,
            "opt_t1_move": opt_t1_move,
            "opt_tgt_move": opt_tgt_move,
            "rr": round(rr_ratio, 2),
            "put_strike": suggest_put_strike(entry_price),
            "score": score,
        }
    except Exception:
        return "error", None


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(message)
        return
    url = "https://" + f"api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=20)
    resp.raise_for_status()


def main() -> None:
    expiry_month = get_expiry_month()
    raw_matches = []
    rejected_notes = []
    ok_count = 0
    err_count = 0

    for sym in FNO_SYMBOLS:
        status, payload = evaluate_stock(sym)
        if status == "ok" and isinstance(payload, dict):
            ok_count += 1
            raw_matches.append(payload)
        elif status == "rejected" and isinstance(payload, str):
            ok_count += 1
            rejected_notes.append(payload)
        elif status == "skip":
            ok_count += 1
        else:
            err_count += 1

    raw_matches.sort(key=lambda x: (x["score"], x["rr"]), reverse=True)

    matches = []
    skipped_earnings = []
    for m in raw_matches:
        if has_upcoming_earnings(m["symbol"], days_ahead=14):
            skipped_earnings.append(m["symbol"])
        else:
            matches.append(m)

    health_line = f"🔎 *Scanned:* {ok_count}/{len(FNO_SYMBOLS)} OK"
    if err_count > 0:
        health_line += f" ({err_count} failed)"

    if not matches:
        lines = [
            "📊 *Mohit Positional Setup v4 (PUT Scan)*\n",
            "Aaj koi high-conviction PUT setup (Score ≥ 60) pass nahi hua. No trade day — capital safe rakho!\n",
            health_line,
        ]
        if rejected_notes:
            lines.append("⛔ *Filtered Out:* " + "; ".join(rejected_notes[:6]))
        if skipped_earnings:
            lines.append("🚫 *Skipped (Earnings <14d):* " + ", ".join(skipped_earnings[:5]))
        send_telegram("\n".join(lines))
        return

    top_picks = matches[:2]
    mode_tag = "Morning Gap-Checked" if top_picks[0]["morning_mode"] else "EOD Scan"
    lines = [f"🎯 *Mohit Positional Setup v4 — Best PUT Trades ({mode_tag})*\n"]

    for idx, m in enumerate(top_picks, 1):
        badge = "🥇 BEST PICK" if idx == 1 else "🥈 RUNNER-UP"
        gap_info = f" | Live vs Prev Close: {m['gap_pct']:+}%" if m["morning_mode"] else f" ({m['pct_chg']:+}%)"
        lines.append(
            f"{badge}: *{m['symbol']} {expiry_month} {m['put_strike']} PE* ({m['setup_type']}, {int(m['wick_pct'])}% wick)\n"
            f"• Spot Entry: ₹{m['close']}{gap_info}\n"
            f"• Stop-Loss (Resistance): ₹{m['sl']}\n"
            f"• T1 (Fixed 1.5R): ₹{m['t1']} | T2 (Live 20 EMA): ₹{m['target']}\n"
            f"• Est. Option (~0.55Δ): SL -₹{m['opt_sl_move']} | T1 +₹{m['opt_t1_move']} | T2 +₹{m['opt_tgt_move']}\n"
            f"• R:R = 1:{m['rr']} | Vol: {m['vol_ratio']}x | RSI: {m['rsi']} | Score: {m['score']}/100\n"
        )

    if len(matches) > 2:
        others = ", ".join(f"{m['symbol']} ({m['score']})" for m in matches[2:6])
        lines.append(f"📋 *Other Matches ({len(matches)-2}):* {others}")

    if rejected_notes:
        lines.append("⛔ *Filtered Out:* " + "; ".join(rejected_notes[:5]))

    if skipped_earnings:
        lines.append("🚫 *Auto-Skipped (Earnings <14d):* " + ", ".join(skipped_earnings[:5]))

    lines.append(f"\n{health_line}")
    lines.append("⚠️ *Check:* Broker option chain par exact strike, tight Bid-Ask & max 1–2% risk.")

    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
    
