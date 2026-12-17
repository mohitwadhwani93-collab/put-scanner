import calendar
from datetime import datetime, timedelta, timezone
import os
import pandas as pd
import requests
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


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def to_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df


def get_expiry_month(min_dte: int = 5) -> str:
    today = datetime.now(IST).date()
    year, month = today.year, today.month
    last_day = calendar.monthrange(year, month)[1]
    expiry = datetime(year, month, last_day).date()
    while expiry.weekday() != 1:
        expiry -= timedelta(days=1)
    if (expiry - today).days >= min_dte:
        return expiry.strftime("%b").upper()
    next_month = 1 if month == 12 else month + 1
    next_year = year + 1 if month == 12 else year
    return datetime(next_year, next_month, 1).strftime("%b").upper()


def has_upcoming_earnings(symbol: str, days_ahead: int = 3) -> bool:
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


def suggest_atm_strike(price: float) -> int:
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
    return int(round(price / step) * step)


def get_nifty_regime(target_date) -> tuple[str, str]:
    try:
        df = normalize_df(yf.download("^NSEI", period="3mo", interval="1d", progress=False, auto_adjust=True))
        df = df[[d.date() < target_date for d in df.index]]
        if len(df) < 25:
            return "SIDEWAYS", "NIFTY data insufficient"
        ema20 = df["Close"].ewm(span=20, adjust=False).mean()
        last_close = float(df["Close"].iloc[-1])
        last_ema20 = float(ema20.iloc[-1])
        diff_pct = ((last_close - last_ema20) / last_ema20) * 100.0
        detail = f"NIFTY ₹{last_close:,.0f} vs 20EMA ₹{last_ema20:,.0f} ({diff_pct:+.2f}%)"
        if diff_pct > 0.50:
            return "BULL", detail
        if diff_pct < -0.50:
            return "BEAR", detail
        return "SIDEWAYS", detail
    except Exception:
        return "SIDEWAYS", "NIFTY check failed"


def evaluate_trap(symbol: str, target_date) -> tuple[str, dict | None]:
    try:
        ticker = f"{symbol}.NS"
        ddf = normalize_df(yf.download(ticker, period="1mo", interval="1d", progress=False, auto_adjust=True))
        idf = normalize_df(yf.download(ticker, period="20d", interval="15m", progress=False, auto_adjust=True))
        if ddf.empty or idf.empty or len(ddf) < 3:
            return "error", None

        prev_daily = ddf[[d.date() < target_date for d in ddf.index]]
        if prev_daily.empty:
            return "error", None
        prev_h = float(prev_daily.iloc[-1]["High"])
        prev_l = float(prev_daily.iloc[-1]["Low"])

        idf = to_ist_index(idf)
        today_bars = idf[[d.date() == target_date for d in idf.index]]
        if today_bars.empty:
            return "error", None

        fb = today_bars.iloc[0]
        if fb.name.hour != 9 or fb.name.minute != 15:
            return "skip", None

        o, h, l, c, v = float(fb["Open"]), float(fb["High"]), float(fb["Low"]), float(fb["Close"]), float(fb["Volume"])
        br = h - l
        if br <= 0 or c <= 0:
            return "skip", None

        prior_fb_vols = []
        for d, grp in idf.groupby(idf.index.date):
            if d >= target_date or grp.empty:
                continue
            g0 = grp.iloc[0]
            if g0.name.hour == 9 and g0.name.minute == 15:
                prior_fb_vols.append(float(g0["Volume"]))
        avg_fb_vol = (sum(prior_fb_vols[-10:]) / len(prior_fb_vols[-10:])) if len(prior_fb_vols) >= 3 else 0.0
        rvol = (v / avg_fb_vol) if avg_fb_vol > 0 else 0.0

        body_pct = (abs(c - o) / br) * 100.0
        side = None
        wick_pct = 0.0
        sl = risk = level_swept = 0.0

        if l < prev_l and c > prev_l and c > o:
            side = "CE"
            wick_pct = ((min(o, c) - l) / br) * 100.0
            sl = l
            risk = c - l
            level_swept = prev_l
        elif h > prev_h and c < prev_h and c < o:
            side = "PE"
            wick_pct = ((h - max(o, c)) / br) * 100.0
            sl = h
            risk = h - c
            level_swept = prev_h

        if not side:
            return "skip", None

        risk_pct = (risk / c) * 100.0
        if not (0.25 <= risk_pct <= 2.50):
            return "skip", None

        score = int(min(100, wick_pct + (rvol * 15) + body_pct * 0.3))
        t1 = (c + 1.5 * risk) if side == "CE" else (c - 1.5 * risk)
        t2 = (c + 2.5 * risk) if side == "CE" else (c - 2.5 * risk)

        return "ok", {
            "symbol": symbol,
            "side": side,
            "entry": round(c, 2),
            "sl": round(sl, 2),
            "t1": round(t1, 2),
            "t2": round(t2, 2),
            "level": round(level_swept, 2),
            "risk_pct": round(risk_pct, 2),
            "wick_pct": round(wick_pct, 0),
            "rvol": round(rvol, 2),
            "score": score,
            "strike": suggest_atm_strike(c),
            "opt_sl": round(risk * 0.55, 2),
            "opt_t1": round(1.5 * risk * 0.55, 2),
            "opt_t2": round(2.5 * risk * 0.55, 2),
            "live_ltp": round(float(today_bars.iloc[-1]["Close"]), 2),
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
    now_ist = datetime.now(IST)
    target_date = now_ist.date()

    probe = normalize_df(yf.download("^NSEI", period="10d", interval="15m", progress=False, auto_adjust=True))
    if not probe.empty:
        probe = to_ist_index(probe)
        latest_session = max(d.date() for d in probe.index)
        if target_date not in set(d.date() for d in probe.index):
            target_date = latest_session

    regime, regime_detail = get_nifty_regime(target_date)
    expiry_month = get_expiry_month()

    ce_traps = []
    pe_traps = []
    ok_cnt = err_cnt = 0

    for sym in FNO_SYMBOLS:
        st, payload = evaluate_trap(sym, target_date)
        if st == "ok" and isinstance(payload, dict):
            ok_cnt += 1
            if payload["side"] == "CE":
                ce_traps.append(payload)
            else:
                pe_traps.append(payload)
        elif st == "skip":
            ok_cnt += 1
        else:
            err_cnt += 1

    ce_traps.sort(key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)
    pe_traps.sort(key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)

    ce_clean = [t for t in ce_traps if not has_upcoming_earnings(t["symbol"], days_ahead=3)]
    pe_clean = [t for t in pe_traps if not has_upcoming_earnings(t["symbol"], days_ahead=3)]

    d_label = target_date.strftime("%d %b %Y")
    health = f"🔎 *Scanned:* {ok_cnt}/{len(FNO_SYMBOLS)} OK" + (f" ({err_cnt} failed)" if err_cnt else "")
    reg_badge = "🟢 BULL" if regime == "BULL" else ("🔴 BEAR" if regime == "BEAR" else "⚪ SIDEWAYS")

    if regime == "SIDEWAYS":
        lines = [
            f"🎯 *Mohit v7 Regime Trap ({d_label})*",
            f"🧭 *Market Mode:* {reg_badge} — {regime_detail}\n",
            "🛡️ *Aaj NO REAL TRADE* (Sideways chop se bachao — 2Y data: -48.76R saved!)\n",
        ]
        all_clean = sorted(ce_clean + pe_clean, key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)
        if all_clean:
            w = all_clean[0]
            lines.append(
                f"👀 *Paper / Watchlist Only:* {w['symbol']} {expiry_month} {w['strike']} {w['side']}\n"
                f"• Level Swept: ₹{w['level']} | 9:30 Entry: ₹{w['entry']} | SL: ₹{w['sl']}\n"
                f"• T1: ₹{w['t1']} | T2: ₹{w['t2']} | Score: {w['score']}/100"
            )
        lines.append(f"\n{health}")
        send_telegram("\n".join(lines))
        return

    pool = ce_clean if regime == "BULL" else pe_clean
    side_name = "CE PDL Sweep" if regime == "BULL" else "PE PDH Sweep"

    if not pool:
        send_telegram(
            f"🎯 *Mohit v7 Regime Trap ({d_label})*\n"
            f"🧭 *Market Mode:* {reg_badge} — {regime_detail}\n\n"
            f"Aaj koi clean *{side_name}* trap nahi mila (`No Trade`).\n\n{health}"
        )
        return

    best = pool[0]
    swept_label = "PDL" if best["side"] == "CE" else "PDH"
    reclaim_label = "Green Reclaim" if best["side"] == "CE" else "Red Reclaim"
    sl_label = "15m Low" if best["side"] == "CE" else "15m High"

    lines = [
        f"🎯 *Mohit v7 — BEST TRADE ({d_label})*",
        f"🧭 *Market Mode:* {reg_badge} — {regime_detail}\n",
        f"🥇 *{best['symbol']} {expiry_month} {best['strike']} {best['side']}* ({side_name})",
        f"• Swept {swept_label}: ₹{best['level']} → 15m {reclaim_label}",
        f"• Entry (9:30 Close): ₹{best['entry']} _(LTP now: ₹{best['live_ltp']})_",
        f"• Stop-Loss ({sl_label}): ₹{best['sl']} ({best['risk_pct']}% risk)",
        f"• T1 (1.5R): ₹{best['t1']} | *T2 (2.5R Main): ₹{best['t2']}*",
        f"• Est. Option (~0.55Δ): SL -₹{best['opt_sl']} | T1 +₹{best['opt_t1']} | T2 +₹{best['opt_t2']}",
        f"• Wick: {int(best['wick_pct'])}% | RVol: {best['rvol']}x | Score: {best['score']}/100\n",
    ]

    if len(pool) > 1:
        others = ", ".join(f"{t['symbol']} ({t['score']})" for t in pool[1:4])
        lines.append(f"📋 *Next {best['side']} Traps:* {others}")

    lines.append(f"\n{health}")
    lines.append("⚠️ *Rules:* Live candle confirm, max 1% risk (1 lot), hard exit by *3:15 PM IST*.")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
    
