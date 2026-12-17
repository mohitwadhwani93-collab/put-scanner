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


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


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


def build_daily_candidates(symbol: str, daily_df: pd.DataFrame) -> dict:
    out = {}
    if len(daily_df) < 35:
        return out

    df = daily_df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["RSI14"] = compute_rsi(df["Close"], 14)
    df["AVG_VOL20"] = df["Volume"].rolling(20).mean()
    df["HIGH10"] = df["High"].rolling(10).max()
    df["LOW10"] = df["Low"].rolling(10).min()

    dates = [d.date() for d in df.index]

    for i in range(25, len(df)):
        prev = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]

        p_open = float(prev["Open"])
        p_high = float(prev["High"])
        p_low = float(prev["Low"])
        p_close = float(prev["Close"])
        p_vol = float(prev["Volume"])
        p_ema20 = float(prev["EMA20"])
        p_rsi = float(prev["RSI14"])
        p_avg_vol = float(prev["AVG_VOL20"])
        p_h10 = float(prev["HIGH10"])
        p_l10 = float(prev["LOW10"])
        p2_close = float(prev2["Close"])

        candle_range = p_high - p_low
        if p_l10 <= 0 or p_avg_vol <= 0 or p2_close <= 0 or candle_range <= 0:
            continue

        range_pct = ((p_h10 - p_l10) / p_l10) * 100.0
        pct_chg = ((p_close - p2_close) / p2_close) * 100.0
        vol_ratio = p_vol / p_avg_vol
        upper_wick_pct = ((p_high - max(p_open, p_close)) / candle_range) * 100.0
        clv = (p_close - p_low) / candle_range

        if range_pct > 11.5:
            continue

        is_ce = (
            p_close > p_ema20
            and 50.0 <= p_rsi <= 70.0
            and p_close > p_open
            and pct_chg >= 0.30
            and clv >= 0.55
            and vol_ratio >= 1.0
        )

        is_pe_red = (
            p_close > p_ema20
            and 50.0 <= p_rsi <= 72.0
            and p_close < p_open
            and pct_chg <= -0.30
            and vol_ratio >= 1.0
            and (clv <= 0.50 or upper_wick_pct >= 30.0)
        )
        is_pe_wick = (
            p_close > p_ema20
            and 50.0 <= p_rsi <= 72.0
            and upper_wick_pct >= 40.0
            and clv <= 0.45
            and vol_ratio >= 1.2
        )
        is_pe = is_pe_red or is_pe_wick

        if not (is_ce or is_pe):
            continue

        side = "CE" if is_ce else "PE"

        score = 0
        if range_pct <= 5.5:
            score += 20
        elif range_pct <= 8.5:
            score += 14
        else:
            score += 8

        if vol_ratio >= 1.8:
            score += 20
        elif vol_ratio >= 1.3:
            score += 15
        else:
            score += 10

        if side == "CE":
            score += 20 if (clv >= 0.70 and upper_wick_pct <= 25.0) else 14
        else:
            score += 20 if (clv <= 0.40 or upper_wick_pct >= 40.0) else 14

        out[dates[i]] = {
            "symbol": symbol,
            "side": side,
            "prev_high": p_high,
            "prev_low": p_low,
            "prev_close": p_close,
            "range_pct": round(range_pct, 1),
            "vol_ratio": round(vol_ratio, 2),
            "rsi": round(p_rsi, 1),
            "daily_score": score,
        }

    return out


def evaluate_intraday_trade(bias: dict, day_bars: pd.DataFrame) -> dict | None:
    if day_bars.empty or len(day_bars) < 3:
        return None

    first_bar = day_bars.iloc[0]
    if first_bar.name.hour != 9 or first_bar.name.minute != 15:
        return None

    b_open = float(first_bar["Open"])
    b_high = float(first_bar["High"])
    b_low = float(first_bar["Low"])
    b_close = float(first_bar["Close"])
    b_range = b_high - b_low
    if b_range <= 0 or b_close <= 0:
        return None

    side = bias["side"]
    prev_high = bias["prev_high"]
    prev_low = bias["prev_low"]
    prev_close = bias["prev_close"]

    ext_pct = ((b_close - prev_close) / prev_close) * 100.0
    body_pct = (abs(b_close - b_open) / b_range) * 100.0

    if side == "CE":
        if not (b_close > prev_high and b_close > b_open and 0.0 < ext_pct <= 2.5):
            return None
        entry = b_close
        sl = b_low
        risk = entry - sl
    else:
        if not (b_close < prev_low and b_close < b_open and -2.5 <= ext_pct < 0.0):
            return None
        entry = b_close
        sl = b_high
        risk = sl - entry

    risk_pct = (risk / entry) * 100.0
    if risk <= 0 or not (0.30 <= risk_pct <= 2.50):
        return None

    m_score = 0
    if body_pct >= 65.0:
        m_score += 20
    elif body_pct >= 45.0:
        m_score += 14
    else:
        m_score += 8

    abs_ext = abs(ext_pct)
    if 0.3 <= abs_ext <= 1.3:
        m_score += 20
    elif abs_ext <= 2.0:
        m_score += 12
    else:
        m_score += 6

    total_score = bias["daily_score"] + m_score

    t1 = entry + 1.5 * risk if side == "CE" else entry - 1.5 * risk
    t2 = entry + 2.5 * risk if side == "CE" else entry - 2.5 * risk

    follow_bars = day_bars.iloc[1:]
    follow_bars = follow_bars[
        (follow_bars.index.hour < 15)
        | ((follow_bars.index.hour == 15) & (follow_bars.index.minute <= 0))
    ]
    if follow_bars.empty:
        return None

    outcome_15 = "EOD"
    r_15 = 0.0
    outcome_25 = "EOD"
    r_25 = 0.0
    decided_15 = False
    decided_25 = False

    for _, row in follow_bars.iterrows():
        hi = float(row["High"])
        lo = float(row["Low"])
        if side == "CE":
            sl_hit = lo <= sl
            t1_hit = hi >= t1
            t2_hit = hi >= t2
        else:
            sl_hit = hi >= sl
            t1_hit = lo <= t1
            t2_hit = lo <= t2

        if not decided_15:
            if sl_hit:
                outcome_15, r_15, decided_15 = "SL", -1.0, True
            elif t1_hit:
                outcome_15, r_15, decided_15 = "T1", 1.5, True

        if not decided_25:
            if sl_hit:
                outcome_25, r_25, decided_25 = "SL", -1.0, True
            elif t2_hit:
                outcome_25, r_25, decided_25 = "T2", 2.5, True

        if decided_15 and decided_25:
            break

    last_close = float(follow_bars.iloc[-1]["Close"])
    eod_r = ((last_close - entry) / risk) if side == "CE" else ((entry - last_close) / risk)
    if not decided_15:
        r_15 = round(eod_r, 2)
    if not decided_25:
        r_25 = round(eod_r, 2)

    return {
        "symbol": bias["symbol"],
        "side": side,
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "risk_pct": round(risk_pct, 2),
        "score": total_score,
        "outcome_15": outcome_15,
        "r_15": r_15,
        "outcome_25": outcome_25,
        "r_25": r_25,
    }


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(message)
        return
    url = "https://" + f"api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=20)
    resp.raise_for_status()


def max_losing_streak(r_values: list[float]) -> int:
    best = cur = 0
    for r in r_values:
        if r < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> None:
    by_date: dict = {}
    scanned_ok = 0
    scanned_err = 0

    for sym in FNO_SYMBOLS:
        ticker = f"{sym}.NS"
        try:
            daily_df = normalize_df(yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True))
            if daily_df.empty or len(daily_df) < 35:
                scanned_err += 1
                continue
            daily_candidates = build_daily_candidates(sym, daily_df)
            if not daily_candidates:
                scanned_ok += 1
                continue

            intraday_df = normalize_df(yf.download(ticker, period="60d", interval="15m", progress=False, auto_adjust=True))
            if intraday_df.empty:
                scanned_err += 1
                continue
            intraday_df = to_ist_index(intraday_df)

            for d, grp in intraday_df.groupby(intraday_df.index.date):
                if d not in daily_candidates:
                    continue
                trade = evaluate_intraday_trade(daily_candidates[d], grp)
                if trade:
                    trade["date"] = d
                    by_date.setdefault(d, []).append(trade)

            scanned_ok += 1
        except Exception:
            scanned_err += 1

    all_days = sorted(by_date.keys())
    if not all_days:
        send_telegram(
            f"📊 *v5 Top-1 Backtest (60D)*\n\nKoi valid trade nahi mila.\n🔎 Scanned: {scanned_ok}/{len(FNO_SYMBOLS)} OK ({scanned_err} failed)"
        )
        return

    top1_trades = []
    for d in all_days:
        cands = sorted(by_date[d], key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)
        top1_trades.append(cands[0])

    n = len(top1_trades)
    ce_trades = [t for t in top1_trades if t["side"] == "CE"]
    pe_trades = [t for t in top1_trades if t["side"] == "PE"]

    r15_vals = [t["r_15"] for t in top1_trades]
    r25_vals = [t["r_25"] for t in top1_trades]

    wins_15 = sum(1 for r in r15_vals if r > 0)
    losses_15 = sum(1 for r in r15_vals if r < 0)
    t1_hits = sum(1 for t in top1_trades if t["outcome_15"] == "T1")
    sl_hits = sum(1 for t in top1_trades if t["outcome_15"] == "SL")
    eod_exits = sum(1 for t in top1_trades if t["outcome_15"] == "EOD")

    total_r15 = round(sum(r15_vals), 2)
    avg_r15 = round(total_r15 / n, 2)
    win_rate_15 = round((wins_15 / n) * 100, 1)
    gross_win = sum(r for r in r15_vals if r > 0)
    gross_loss = abs(sum(r for r in r15_vals if r < 0))
    pf_15 = round(gross_win / gross_loss, 2) if gross_loss > 0 else 99.0
    streak_15 = max_losing_streak(r15_vals)

    total_r25 = round(sum(r25_vals), 2)
    avg_r25 = round(total_r25 / n, 2)
    win_rate_25 = round((sum(1 for r in r25_vals if r > 0) / n) * 100, 1)

    ce_r = round(sum(t["r_15"] for t in ce_trades), 2)
    pe_r = round(sum(t["r_15"] for t in pe_trades), 2)
    ce_wr = round((sum(1 for t in ce_trades if t["r_15"] > 0) / len(ce_trades)) * 100, 1) if ce_trades else 0.0
    pe_wr = round((sum(1 for t in pe_trades if t["r_15"] > 0) / len(pe_trades)) * 100, 1) if pe_trades else 0.0

    start_d = all_days[0].strftime("%d %b")
    end_d = all_days[-1].strftime("%d %b %Y")

    recent_lines = []
    for t in top1_trades[-8:]:
        icon = "✅" if t["r_15"] > 0 else ("❌" if t["r_15"] < 0 else "➖")
        recent_lines.append(
            f"{icon} {t['date'].strftime('%d %b')} | *{t['symbol']} {t['side']}* | {t['outcome_15']} ({t['r_15']:+}R)"
        )

    msg = "\n".join([
        f"📊 *v5 Top-1/Day Intraday Backtest ({start_d} – {end_d})*",
        f"🔎 *Scanned:* {scanned_ok}/{len(FNO_SYMBOLS)} OK ({scanned_err} failed)\n",
        f"📈 *Total Top-1 Trades:* {n} (CE: {len(ce_trades)} | PE: {len(pe_trades)})",
        f"🎯 *With 1.5R Target (T1):*",
        f"• Win Rate: *{win_rate_15}%* ({wins_15}W / {losses_15}L)",
        f"• Hits: T1={t1_hits} | SL={sl_hits} | EOD Exit={eod_exits}",
        f"• Net Return: *{total_r15:+}R* (Avg {avg_r15:+}R/trade)",
        f"• Profit Factor: *{pf_15}* | Max Losing Streak: *{streak_15}*\n",
        f"🚀 *With 2.5R Target (T2):* WR {win_rate_25}% | Net *{total_r25:+}R* (Avg {avg_r25:+}R/trade)\n",
        f"⚖️ *CE vs PE (at 1.5R):*",
        f"• CE: {len(ce_trades)} trades | WR {ce_wr}% | *{ce_r:+}R*",
        f"• PE: {len(pe_trades)} trades | WR {pe_wr}% | *{pe_r:+}R*\n",
        "🗓 *Last 8 Trades:*",
        *recent_lines,
        "\n⚠️ _Spot-price backtest (brokerage/slippage/theta excluded).Conservative tie-break: same-bar SL+Target counted as SL._",
    ])
    send_telegram(msg)


if __name__ == "__main__":
    main()
